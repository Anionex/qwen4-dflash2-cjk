"""Train paired width x loss arms against fixed, native live verification targets."""
import argparse, gc, json, time, math, random, os, sys
from pathlib import Path
import torch
from specforge.optimizer import BF16Optimizer
from safetensors.torch import load_file,save_file
import factor_model as fm
import factor_data as fd
import experiment as e
import train

ARMS={'A':(False,False),'B':(False,True),'C':(True,False),'D':(True,True)}

def save(path,m):
    tmp=path.with_suffix('.part')
    save_file({k:v.detach().contiguous().cpu() for k,v in m.state_dict().items()},tmp)
    tmp.replace(path)
    return e.sha(path)

def run(bank,root,arm,plan,info,spec,cal):
    wide,rank=ARMS[arm]
    stepdir=root/arm
    stepdir.mkdir(exist_ok=True)
    assert not (stepdir/'final.json').exists()
    seed=spec['seed']
    torch.manual_seed(seed)
    m=fm.model()
    fm.install(m,wide,seed)
    assert fm.signature(m,bank.cal_batch()[0])==cal['signature']
    rt=fm.runtime(m,seed,spec['anchors'],spec['chunk']).train()
    opt=BF16Optimizer(rt,lr=spec['lr'],total_steps=len(plan),warmup_ratio=.05,max_grad_norm=1.,weight_decay=0.)
    n=sum(p.numel() for p in opt.model_params)
    expected=cal['trainable_wide']-(0 if wide else 5*3*3072*2048)
    assert n==expected,(n,expected)
    coef=cal['ratio'] if rank else 0.
    torch.cuda.reset_peak_memory_stats()
    t0=time.monotonic()
    gpu=0.
    start=[p.detach().clone() for p in opt.model_params]
    def displacement():
        pairs=zip(opt.model_params,start)
        with torch.no_grad():
            num=sum((p.float()-s.float()).square().sum() for p,s in pairs)
            den=sum(s.float().square().sum() for s in start)
        return float((num/den).sqrt())
    print('begin',root.name,arm,n,round(coef,5),flush=True)
    details=[]
    visits=0
    for step,visits_plan in enumerate(plan,1):
        batch=bank.pack(visits_plan)
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record()
        base,penalty,den,(accepted,chains)=fm.loss(rt,batch,step-1,len(plan),audit=step==1)
        value=(base+coef*penalty)/den
        assert int(chains)==sum(len(x['indices']) for x in visits_plan)
        assert math.isclose(float(den),len(visits_plan),rel_tol=2e-6,abs_tol=1e-6)
        assert torch.isfinite(value)
        visits+=int(chains)
        (base+coef*penalty).backward()
        torch._foreach_mul_([p.grad for p in opt.model_params if p.grad is not None],den.reciprocal())
        lr=opt.get_learning_rate()
        norm=float(opt.step(loss_denominator=den))
        b.record()
        b.synchronize()
        gpu+=a.elapsed_time(b)/1000.
        event=dict(step=step,loss=float(value.detach()),base=float((base/den).detach()),
                   penalty=float((penalty/den).detach()),grad_norm=norm,lr=lr,
                   anchors=int(chains),focus=sum(v['focus'] for v in visits_plan),
                   prefix=1+float(accepted/chains),gpu_seconds=gpu,elapsed=time.monotonic()-t0)
        if step in spec['checkpoints']:
            path=stepdir/f'step-{step:04}.safetensors'
            event.update(displacement=displacement(),peak_allocated=torch.cuda.max_memory_allocated(),sha256=save(path,m))
        elif spec.get('rolling') and step%spec['rolling']==0:
            home=root.parent/'rolling'
            home.mkdir(exist_ok=True)
            receipt=save(home/'draft.safetensors',m)
            e.atomic_json(home/'receipt.json',dict(tag=root.name,arm=arm,step=step,sha256=receipt))
        details.append(event)
        with (stepdir/'progress.jsonl').open('a') as out:print(json.dumps(event,allow_nan=False),file=out)
        if step in spec['checkpoints'] or step%20==0 or step==1:
            print(arm,step,'loss',round(event['loss'],3),'proxy',round(event['prefix'],4),
                  'norm',round(norm,3),'gpu_s',round(gpu,2),'seconds',round(event['elapsed'],1),
                  'GB',round(torch.cuda.max_memory_allocated()/1e9,2),flush=True)
    assert visits==info['anchors']
    assert sum(t['focus'] for t in details)==info['focus']
    result=dict(arm=arm,width=9216 if wide else 6144,coefficient=coef,trainable=n,schedule=info['sha256'],
        identity=fd.digest(spec),checkpoints=[t for t in details if 'sha256' in t],
        clipped=sum(t['grad_norm']>1 for t in details),steps=len(details),elapsed=time.monotonic()-t0,
        gpu_seconds=gpu,log=e.sha(stepdir/'progress.jsonl'))
    e.atomic_json(stepdir/'final.json',result)
    print('complete',root.name,arm,round(gpu,2),round(result['elapsed'],2),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--bank',required=True)
    p.add_argument('--tag',required=True)
    p.add_argument('--seed',type=int,default=719)
    p.add_argument('--lr',type=float,default=1e-5)
    p.add_argument('--steps',type=int,default=64)
    p.add_argument('--batch',type=int,default=4)
    p.add_argument('--anchors',type=int,default=24)
    p.add_argument('--chunk',type=int,default=16)
    p.add_argument('--arms',nargs='+',default=list(ARMS),choices=list(ARMS))
    p.add_argument('--save',nargs='+',type=int,default=[16,32,64])
    p.add_argument('--exclusive',action='store_true')
    p.add_argument('--rolling',type=int,default=0)
    p.add_argument('--calibration',default='stage200')
    a=p.parse_args()
    assert e.sha(e.BIND)==e.BIND_SHA and e.sha(e.BASE/'model.safetensors')==e.bench.locked_draft('incoai')[1]
    bank=fd.Bank(e.D/a.bank)
    cal=e.read(e.D/a.calibration/'calibration.json')
    assert cal['script']==e.sha(Path(fm.__file__))
    if a.bank!=a.calibration:
        assert (e.D/a.calibration/'stage.json').is_file()
        assert cal['ids']==bank.calibration
    else:assert cal['bank']==e.sha(bank.path/'stage.json')
    root=e.D/'factor'/a.tag
    root.mkdir(exist_ok=False,parents=True)
    plan,info=bank.schedule(a.seed,a.steps,a.batch,a.anchors)
    assert set(cal['ids']).isdisjoint(v['id'] for u in plan for v in u)
    spec=dict(**vars(a),checkpoints=sorted({k for k in a.save if 0<k<=a.steps}|{a.steps}),bank_receipt=bank.meta,
        cal=cal,schedule=info,engine='SpecForge sdpa',precision='BF16 frozen tied tables and draft, FP32 masters',
        gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__),
        code={Path(k).name:e.sha(Path(k)) for k in [__file__,fm.__file__,fd.__file__,e.__file__,train.__file__]})
    e.atomic_json(root/'protocol.json',spec)
    e.atomic_json(root/'schedule.json',plan)
    print('paired plan',info,flush=True)
    for arm in a.arms:
        run(bank,root,arm,plan,info,spec,cal)
        gc.collect()
        torch.cuda.empty_cache()
    print('all done',a.tag,flush=True)
if __name__=='__main__':main()
