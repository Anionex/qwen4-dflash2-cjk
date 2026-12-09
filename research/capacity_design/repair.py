"""Jointly rank the next failed proposal and protect all preceding native hits."""
import argparse, json, gc, math, time
from pathlib import Path
from types import SimpleNamespace
import torch
import torch.nn.functional as F
from specforge.optimizer import BF16Optimizer
from specforge.algorithms.objectives.inputs import prepare_blocks
import experiment as e
import factor_data as fd
import factor_model as fm
import factor_train as ft
import train

def targets(bank,visits):
    batch,focus,conf=bank.pack(visits)
    accepted=torch.zeros_like(batch['anchors'],device='cpu')
    for j,x in enumerate(visits):
        row=bank.rows[x['id']]
        accepted[j,:len(x['indices'])]=torch.tensor([row['visits'][k][3] for k in x['indices']])
    assert ((accepted>=0)&(accepted<=7)).all()
    return batch,accepted.cuda(),conf

def penalty(m,h,prev,y,protected,scale,mode):
    # The target and sixteen distinct negatives include every possible native rival.
    # The teacher label is used only in the loss, never to construct a model input.
    z=m.compute_logits(h)
    neg=z.detach().scatter(1,y[:,None],-torch.inf).topk(16,-1).indices
    ids=torch.cat([y[:,None],neg],1)
    unary=z.gather(1,ids)
    selected=m.candidate_selector.score_candidates(candidate_ids=ids,unary_logits=unary,
                  hidden_states=h,predecessor_ids=prev).float()
    cut=unary[:,-1].float()-unary[:,0].float()
    # Once admitted, the target competes with fifteen other tokens.
    gap=selected[:,1:16].amax(1)-selected[:,0]
    if mode=='hinge':
        loss=F.relu(.5+cut)+F.relu(.5+gap)
    elif mode=='ce':
        loss=F.softplus(.5+cut)+torch.logsumexp(selected[:,:16]-selected[:,:1],dim=1)
    elif mode=='band':
        # Concentrate force on close races while preserving the full KL on all positions.
        loss=torch.sigmoid((cut+.2)*1.5)+torch.sigmoid((gap+.2)*1.5)
    else:raise ValueError(mode)
    return (loss*scale).sum(),torch.stack([protected.sum(),(~protected).sum(),
        (cut.detach()>0).sum(),(gap.detach()>0).sum()])

def objective(rt,data,iteration,args,audit=False):
    batch,accept,conf=data
    m=rt.draft_model
    capture=[]
    handle=m.register_forward_hook(lambda _,__,out:capture.append(out.hidden_states))
    try:y=rt(batch,step=iteration,total_steps=args.steps,collect_detailed_metrics=False)
    finally:handle.remove()
    assert len(capture)==1 and not y.terms
    a=batch['anchors']
    keep=batch['anchor_keep']
    slots=torch.arange(7,device='cuda')
    h=capture[0].reshape(*a.shape,8,2048)[:,:,1:]
    with torch.no_grad():
        blocks=prepare_blocks(m.config.draft,batch)
        labels=blocks.labels[:,:,1:]
        valid=blocks.weights[:,:,1:].bool()&keep[:,:,None]
        protected=slots<accept[:,:,None]
        eligible=valid&(slots<=accept[:,:,None])
        previous=torch.cat([batch['input_ids'].gather(1,a)[:,:,None],labels[:,:,:-1]],-1)
        if audit:
            assert torch.equal(valid[:,:,0],keep)
            assert torch.equal(previous[:,:,0][keep],blocks.input_ids.reshape(*a.shape,8)[:,:,0][keep])
            assert (batch['input_ids'].gather(1,a+1)[keep]==labels[:,:,0][keep]).all()
            hidden=batch[e.HEAD_KEY][torch.arange(len(a),device='cuda')[:,None],a][keep]
            teacher=m.lm_head(hidden).float().softmax(-1)
            assert (teacher.argmax(1)==labels[:,:,0][keep]).all()
            assert (teacher.amax(1)-conf[keep]).abs().max()<3e-5
            assert (previous[eligible]>=0).all() and (labels[eligible]>=0).all()
        scale=keep.sum(1).float().reciprocal()[:,None,None]
        weights=torch.where(protected,args.protect,1.)*scale
        assert int(y.ratios['accepted_draft_tokens'][1])==int(keep.sum())
    inputs=[u[eligible].split(128) for u in (h,previous,labels,protected,weights)]
    total=0
    counts=0
    for part in zip(*inputs,strict=True):
        term,stat=penalty(m,*part,args.mode)
        total=total+term
        counts=counts+stat
    return y.numerator,total,y.denominator,counts

def runtime(m,a):
    return train.runtime_for(m,SimpleNamespace(anchors=a.anchors,objective=a.objective,selector=1.,
        chunk=16,checkpoint_loss=False,weighting='dpace',backend='sdpa',seed=a.seed)).train()

def calibrate(bank,args):
    torch.manual_seed(args.seed)
    m=fm.model()
    rt=runtime(m,args)
    visits=[dict(id=i,indices=list(range(min(24,len(bank.rows[i]['visits']))))) for i in bank.calibration]
    base,extra,den,counts=objective(rt,targets(bank,visits),0,args,True)
    params=[v for v in m.parameters() if v.requires_grad]
    grads=[torch.autograd.grad(v/den,params,retain_graph=True,allow_unused=True) for v in (base,extra)]
    def dot(i,j):return sum((u.float()*v.float()).sum() for u,v in zip(grads[i],grads[j]) if u is not None and v is not None)
    n1,n2=dot(0,0).sqrt(),dot(1,1).sqrt()
    assert min(float(n1),float(n2))>0 and torch.isfinite(n1+n2)
    heads=[p for p in m.candidate_selector.parameters() if p.requires_grad]
    extra.backward()
    assert heads and all(p.grad is not None and p.grad.isfinite().all() and float(p.grad.float().norm())>0 for p in heads)
    return dict(ids=bank.calibration,counts=counts.tolist(),base=float(base.detach()/den),
       penalty=float(extra.detach()/den),ratio=float(n1/n2),cosine=float(dot(0,1)/n1/n2),
       selector_gradients=[float(p.grad.float().norm()) for p in heads])

def run(a):
    bank=fd.Bank(e.D/a.bank)
    assert e.sha(e.BIND)==e.BIND_SHA and e.sha(e.BASE/'model.safetensors')==e.bench.locked_draft('incoai')[1]
    cal=calibrate(bank,a)
    print('calibration',cal,flush=True)
    if a.check:return
    gc.collect()
    torch.cuda.empty_cache()
    plan,info=bank.schedule(a.seed,a.steps,a.batch,a.anchors)
    if a.match:
        parent=e.read(e.D/'factor'/a.match/'protocol.json')
        assert parent['schedule']==info and parent['bank_receipt']==bank.meta
        assert all(getattr(a,k)==parent[k] for k in ('seed','steps','lr','batch','anchors'))
    spec=dict(**vars(a),bank_receipt=bank.meta,schedule=info,cal=cal,arms=['B'],
        checkpoints=sorted(set([a.steps]+a.save)),coefficient=cal['ratio']*a.multiplier,
        code={Path(k).name:e.sha(Path(k)) for k in [__file__,fm.__file__,fd.__file__,ft.__file__,
            e.__file__,train.__file__]},gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__))
    root=e.D/'factor'/a.tag
    home=root/'B'
    home.mkdir(exist_ok=False,parents=True)
    e.atomic_json(root/'protocol.json',spec)
    e.atomic_json(root/'schedule.json',plan)
    torch.manual_seed(a.seed)
    m=fm.model()
    rt=runtime(m,a)
    opt=BF16Optimizer(rt,lr=a.lr,total_steps=a.steps,warmup_ratio=.05,max_grad_norm=1.,weight_decay=0.)
    ckpts=[]
    elapsed=0.
    start=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    for i,visits in enumerate(plan,1):
        batch=targets(bank,visits)
        s,t=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        s.record()
        base,pen,den,counts=objective(rt,batch,i-1,a,i==1)
        assert math.isclose(float(den),a.batch,rel_tol=2e-6,abs_tol=1e-6)
        total=base+spec['coefficient']*pen
        assert torch.isfinite(total)
        total.backward()
        torch._foreach_mul_([p.grad for p in opt.model_params if p.grad is not None],den.reciprocal())
        lr=opt.get_learning_rate()
        norm=float(opt.step(loss_denominator=den))
        t.record()
        t.synchronize()
        elapsed+=s.elapsed_time(t)/1000.
        event=dict(step=i,base=float(base.detach()/den),penalty=float(pen.detach()/den),norm=norm,lr=lr,
                counts=counts.tolist(),anchors=sum(len(v['indices']) for v in visits),gpu_seconds=elapsed,
                elapsed=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())
        if i in spec['checkpoints']:
            event['sha256']=ft.save(home/f'step-{i:04}.safetensors',m)
            ckpts.append(event)
        elif i%100==0:
            ft.save(home/'rolling.safetensors',m)
        with (home/'progress.jsonl').open('a') as log:print(json.dumps(event,allow_nan=False),file=log)
        if i==1 or i%25==0 or i==a.steps:
            print(a.tag,i,round(event['base'],4),round(event['penalty'],4),counts.tolist(),
                  round(norm,3),round(elapsed,2),event['peak'],flush=True)
    e.atomic_json(home/'final.json',dict(arm='B',width=6144,coefficient=spec['coefficient'],identity=fd.digest(spec),
           schedule=info['sha256'],checkpoints=ckpts,log=e.sha(home/'progress.jsonl'),
           gpu_seconds=elapsed,elapsed=time.monotonic()-start))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--bank',required=True)
    p.add_argument('--tag',required=True)
    p.add_argument('--match')
    p.add_argument('--steps',type=int,default=256)
    p.add_argument('--anchors',type=int,default=48)
    p.add_argument('--batch',type=int,default=4)
    p.add_argument('--lr',type=float,default=1e-5)
    p.add_argument('--seed',type=int,default=719)
    p.add_argument('--multiplier',type=float,default=1.)
    p.add_argument('--protect',type=float,default=1.)
    p.add_argument('--mode',choices=['hinge','ce','band'],default='hinge')
    p.add_argument('--objective',choices=['ce','kl'],default='kl')
    p.add_argument('--save',nargs='+',type=int,default=[])
    p.add_argument('--check',action='store_true')
    run(p.parse_args())
if __name__=='__main__':main()
