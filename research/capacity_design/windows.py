"""Use the unmodified SpecForge reductions and one supplemental window-level loss."""
from pathlib import Path
from types import SimpleNamespace
import random, time, gc, math, json
import torch
from train import runtime_for
from train_data import cpu_batch,to_device
from verify_cost import WindowSampler
import verify_cost, prefix_objective, train
import experiment as e
import factor_data as fd
import factor_model as fm
from specforge.optimizer import BF16Optimizer
from factor_train import save

def window(bank,seed,steps,batch,width):
    plan,_=bank.schedule(seed,steps,batch,width)
    sampler=WindowSampler(seed)
    for part in plan:
        for v in part:
            d=bank.rows[v['id']]
            v['anchors']=sampler.draw(v['id'],d['prompt_tokens'],d['assistant_tokens'],width)
            v['slots']=sum(min(7,d['tokens']-j-1) for j in v['anchors'])
            del v['indices'],v['focus']
    return plan

def pack(bank,visits):
    rows=[bank.records[v['id']] for v in visits]
    b=cpu_batch(rows)
    a=torch.nn.utils.rnn.pad_sequence([torch.tensor(v['anchors']) for v in visits],batch_first=True)
    b.update(anchors=a,anchor_keep=a>0)
    return to_device(b,'cuda')

def runtime(m,width,batch,weight,objective='kl'):
    options=SimpleNamespace(anchors=width,objective=objective,selector=1.,chunk=width*batch,
                 checkpoint_loss=False,weighting='dpace',backend='sdpa',seed=719)
    if weight:options.verify_cost_weight=weight
    return runtime_for(m,options).train()

def step(rt,b,iteration=0,total=200):
    y=rt(b,step=iteration,total_steps=total,collect_detailed_metrics=False)
    assert not y.terms and int(y.ratios['accepted_draft_tokens'][1])==int(b['anchor_keep'].sum())
    rate=None
    if 'window_cost' in y.ratios:
        num,den=y.ratios['window_cost']
        assert float(den)==b['input_ids'].shape[0] and 0<float(num/den)<=1
        rate=float(num/den)
    return y.numerator,y.denominator,rate,y.ratios['accepted_draft_tokens']

def calibration(bank,width=24):
    m=fm.model()
    batch=len(bank.calibration)
    visits=[]
    for i in bank.calibration:
        d=bank.rows[i]
        visits.append(dict(id=i,anchors=list(range(d['prompt_tokens'],d['prompt_tokens']+min(width,d['assistant_tokens']-1)))))
    b=pack(bank,visits)
    params=[p for p in m.parameters() if p.requires_grad]
    norms=[]
    grads=[]
    for w in [0.,1.]:
        rt=runtime(m,width,batch,w)
        num,den,rate,_=step(rt,b)
        (num/den).backward()
        if w==0:
            base=float((num/den).detach())
            grads=[p.grad.detach().clone() if p.grad is not None else None for p in params]
        else:
            observed=float((num/den).detach())-base
            assert abs(observed-rate)<2.e-5,(observed,rate)
            terms=[(x.float(),p.grad.float()-x.float()) for x,p in zip(grads,params) if x is not None]
            def ip(a,b):return sum((t[a]*t[b]).sum() for t in terms)
            n1,n2=ip(0,0).sqrt(),ip(1,1).sqrt()
            assert min(float(n1),float(n2))>0 and torch.isfinite(n1+n2)
            result=dict(base=base,rate=rate,observed=observed,norm_base=float(n1),norm_extra=float(n2),
                   cosine=float(ip(0,1)/n1/n2),ratio=float(n1/n2),width=width,n=len(visits),
                   anchors=int(b['anchor_keep'].sum()),rows=bank.calibration)
        m.zero_grad(set_to_none=True)
    print('window calibration',result,flush=True)
    return result

def run(bank,root,tag,weight,plan,spec):
    torch.manual_seed(spec['seed'])
    m=fm.model()
    w=spec['width']
    bs=spec['batch']
    rt=runtime(m,w,bs,weight)
    opt=BF16Optimizer(rt,lr=spec['lr'],total_steps=len(plan),warmup_ratio=.05,
                      max_grad_norm=1.,weight_decay=0.)
    path=root/tag
    path.mkdir(exist_ok=False)
    seconds=0.
    clock=time.monotonic()
    ckpts=[]
    torch.cuda.reset_peak_memory_stats()
    for i,visits in enumerate(plan,1):
        batch=pack(bank,visits)
        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start.record()
        num,den,rate,(hit,n)=step(rt,batch,i-1,len(plan))
        assert math.isclose(float(den),bs,rel_tol=2e-6,abs_tol=1.e-6)
        num.backward()
        torch._foreach_mul_([p.grad for p in opt.model_params if p.grad is not None],den.reciprocal())
        lr=opt.get_learning_rate()
        norm=float(opt.step(loss_denominator=den))
        end.record()
        end.synchronize()
        seconds+=start.elapsed_time(end)/1000.
        d=dict(step=i,loss=float(num.detach()/den),rate=rate,lr=lr,norm=norm,anchors=int(n),
               accepted=float(hit/n),tokens=sum(v['slots'] for v in visits),gpu_s=seconds,
               peak=torch.cuda.max_memory_allocated(),elapsed=time.monotonic()-clock)
        if i in spec['checkpoints']:
            d['sha256']=save(path/f'step-{i:04}.safetensors',m)
            ckpts.append(d)
        with (path/'progress.jsonl').open('a') as log:print(json.dumps(d,allow_nan=False),file=log)
        if i==1 or i%25==0 or i in spec['checkpoints']:
            print(tag,i,'rate',rate,'loss',round(d['loss'],4),'norm',round(norm,3),'sec',round(d['elapsed'],1),
                  'GB',round(d['peak']/1e9,2),flush=True)
    e.atomic_json(path/'final.json',dict(arm=tag,width=6144,coefficient=weight,
       schedule=spec['schedule']['sha256'],identity=fd.digest(spec),checkpoints=ckpts,
       log=e.sha(path/'progress.jsonl'),gpu_seconds=seconds,elapsed=time.monotonic()-clock))

def main():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--stage',default='stage1200')
    p.add_argument('--tag',required=True)
    p.add_argument('--steps',type=int,default=320)
    p.add_argument('--width',type=int,default=24)
    p.add_argument('--batch',type=int,default=4)
    p.add_argument('--lr',type=float,default=1.e-5)
    p.add_argument('--seed',type=int,default=719)
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    assert e.sha(e.BIND)==e.BIND_SHA and e.sha(e.BASE/'model.safetensors')==e.bench.locked_draft('incoai')[1]
    bank=fd.Bank(e.D/a.stage)
    cal=calibration(bank,a.width)
    if a.check:return
    gc.collect()
    torch.cuda.empty_cache()
    root=e.D/'factor'/a.tag
    root.mkdir(exist_ok=False,parents=True)
    plan=window(bank,a.seed,a.steps,a.batch,a.width)
    spec=dict(bank=a.stage,bank_receipt=bank.meta,cal=cal,schedule=dict(sha256=fd.digest(plan),
        anchors=sum(len(v['anchors']) for u in plan for v in u),slots=sum(v['slots'] for u in plan for v in u)),
        checkpoints=sorted({a.steps//4,a.steps//2,a.steps}),arms=['A','B'],terms={'A':0.,'B':cal['ratio']},
        code={Path(k).name:e.sha(Path(k)) for k in [__file__,verify_cost.__file__,prefix_objective.__file__,
              fm.__file__,fd.__file__,e.__file__,train.__file__]},**vars(a))
    e.atomic_json(root/'protocol.json',spec)
    e.atomic_json(root/'schedule.json',plan)
    for arm,weight in spec['terms'].items():
        run(bank,root,arm,weight,plan,spec)
        gc.collect()
        torch.cuda.empty_cache()
    print('complete',flush=True)
if __name__=='__main__':main()
