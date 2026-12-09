"""Additional supervision on the first proposal in the unmodified serving architecture."""
import argparse, math, time, json, gc
from pathlib import Path
import torch
import torch.nn.functional as F
from specforge.optimizer import BF16Optimizer
from specforge.algorithms.objectives.inputs import prepare_blocks
import experiment as e
import factor_model as fm
import factor_data as fd
import factor_train as ft
import windows
from long_schedule import evaluate

def alignment(h,t,keep,mode):
    x,y=h[keep].float(),t[keep].detach().float()
    weights=keep.sum(1).float().reciprocal()[:,None].expand_as(keep)[keep]
    if mode=='center':
        x=x-x.mean(0,keepdim=True)
        y=y-y.mean(0,keepdim=True)
    u,v=F.normalize(x),F.normalize(y)
    if mode in ('direct','center'):
        cost=1-(u*v).sum(-1)
    elif mode=='relative':
        # Match within-batch geometry without identifying the two coordinate systems.
        cost=(u@u.T-v@v.T).square().mean(-1)
    else:raise ValueError(mode)
    return (cost*weights).sum()

def loss(rt,b,iteration,steps,mode,audit=False):
    m=rt.draft_model
    tap=[]
    def hook(module,inputs,out):tap.append(out.hidden_states)
    handle=m.register_forward_hook(hook)
    try:num,den,rate,stats=windows.step(rt,b,iteration,steps)
    finally:handle.remove()
    assert len(tap)==1
    a=b['anchors']
    keep=b['anchor_keep']
    h=tap[0].reshape(*a.shape,8,2048)[:,:,1]
    t=b[e.HEAD_KEY][torch.arange(len(a),device='cuda')[:,None],a]
    assert not t.requires_grad and h.requires_grad
    if audit:
        with torch.no_grad():
            blk=prepare_blocks(m.config.draft,b)
            label=b['input_ids'].gather(1,a+1)[keep]
            assert torch.equal(label,blk.labels[:,:,1][keep])
            assert torch.equal(m.lm_head(t[keep]).argmax(-1),label)
            assert torch.equal(blk.weights[:,:,1].bool(),keep)
            # Remove the loss target and re-evaluate the draft from identical causal inputs.
            isolated={k:v for k,v in b.items() if k!=e.HEAD_KEY}
            replay=e.forward(m,isolated,blk).reshape(*a.shape,8,2048)[:,:,1]
            assert torch.equal(h[keep],replay[keep])
    return num,alignment(h,t,keep,mode),den,rate,stats

def calibration(rt,bank,spec,mode):
    visits=[]
    for k in bank.calibration:
        d=bank.rows[k]
        first=d['prompt_tokens']
        visits.append(dict(id=k,anchors=list(range(first,first+min(spec['width'],d['assistant_tokens']-1)))))
    b=windows.pack(bank,visits)
    base,extra,den,rate,(good,n)=loss(rt,b,0,spec['steps'],mode,True)
    params=[p for p in rt.draft_model.backbone.parameters() if p.requires_grad]
    u,v=[torch.autograd.grad(obj/den,params,retain_graph=True,allow_unused=True) for obj in [base,extra]]
    def dot(x,y):return sum((a.float()*c.float()).sum() for a,c in zip(x,y,strict=True)
                             if a is not None and c is not None)
    nu,nv=dot(u,u).sqrt(),dot(v,v).sqrt()
    assert min(float(nu),float(nv))>0 and torch.isfinite(nu+nv)
    return dict(mode=mode,ids=bank.calibration,n=int(n),base=float(base.detach()/den),
               extra=float(extra.detach()/den),ratio=float(nu/nv),cosine=float(dot(u,v)/(nu*nv)),
               window_cost=rate,base_norm=float(nu),extra_norm=float(nv),replay_without_head_matched=True)

def run(bank,a,base,plan):
    torch.manual_seed(base['seed'])
    m=fm.model()
    weight=base['terms']['B']
    rt=windows.runtime(m,base['width'],base['batch'],weight)
    cal=calibration(rt,bank,base,a.mode)
    print('calibrated',cal,flush=True)
    assert math.isclose(cal['window_cost'],base['cal']['rate'],rel_tol=1.e-5)
    if a.check:return
    root=e.D/'factor'/a.tag
    path=root/'B'
    path.mkdir(exist_ok=False,parents=True)
    spec=dict(base,tag=a.tag,arms=['B'],terms={'B':weight},matched=fd.digest(base),
              representation=cal,relative_gradient=a.weight,code=dict(base['code']))
    spec['code'][Path(__file__).name]=e.sha(Path(__file__))
    coefficient=cal['ratio']*a.weight
    spec['alignment_coefficient']=coefficient
    e.atomic_json(root/'protocol.json',spec)
    e.atomic_json(root/'schedule.json',plan)
    opt=BF16Optimizer(rt,lr=spec['lr'],total_steps=len(plan),warmup_ratio=.05,max_grad_norm=1.,weight_decay=0.)
    ckpts=[]
    elapsed=0.
    clock=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    for i,visits in enumerate(plan,1):
        b=windows.pack(bank,visits)
        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start.record()
        num,extra,den,rate,(hit,n)=loss(rt,b,i-1,len(plan),a.mode,i==1)
        val=num+extra*coefficient
        assert torch.isfinite(val) and math.isclose(float(den),spec['batch'],rel_tol=2e-6,abs_tol=1.e-6)
        val.backward()
        torch._foreach_mul_([p.grad for p in opt.model_params if p.grad is not None],den.reciprocal())
        lr=opt.get_learning_rate()
        norm=float(opt.step(loss_denominator=den))
        end.record()
        end.synchronize()
        elapsed+=start.elapsed_time(end)/1000.
        row=dict(step=i,base=float(num.detach()/den),alignment=float(extra.detach()/den),lr=lr,
            rate=rate,norm=norm,anchors=int(n),accepted=float(hit/n),tokens=sum(v['slots'] for v in visits),
            gpu_s=elapsed,elapsed=time.monotonic()-clock,peak=torch.cuda.max_memory_allocated())
        if i in spec['checkpoints']:
            row['sha256']=ft.save(path/f'step-{i:04}.safetensors',m)
            ckpts.append(row)
        with (path/'progress.jsonl').open('a') as f:print(json.dumps(row,allow_nan=False),file=f)
        if i==1 or i%50==0 or i in spec['checkpoints']:
            print(a.tag,i,round(row['base'],4),round(row['alignment'],5),round(norm,3),round(elapsed,2),flush=True)
    e.atomic_json(path/'final.json',dict(arm='B',width=6144,coefficient=coefficient,
        schedule=spec['schedule']['sha256'],identity=fd.digest(spec),checkpoints=ckpts,
        log=e.sha(path/'progress.jsonl'),gpu_seconds=elapsed,elapsed=time.monotonic()-clock))
    del opt,rt,m,b,extra,num,val
    gc.collect()
    torch.cuda.empty_cache()
    evaluate(root,spec,bank)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--match',default='window2400-01')
    p.add_argument('--tag',required=True)
    p.add_argument('--mode',required=True,choices=['direct','center','relative'])
    p.add_argument('--weight',type=float,default=.5)
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    src=e.D/'factor'/a.match
    spec=e.read(src/'protocol.json')
    assert e.sha(e.BIND)==e.BIND_SHA and e.sha(e.BASE/'model.safetensors')==e.bench.locked_draft('incoai')[1]
    for key,digest in spec['code'].items():assert e.sha(Path(__file__).parent/key)==digest,key
    bank=fd.Bank(e.D/spec['bank'])
    assert bank.meta==spec['bank_receipt']
    plan=e.read(src/'schedule.json')
    assert fd.digest(plan)==spec['schedule']['sha256']
    assert not set(bank.calibration)&{v['id'] for part in plan for v in part}
    run(bank,a,spec,plan)
    print('complete',a.tag,flush=True)

if __name__=='__main__':main()
