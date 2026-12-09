"""Different rates on a common longer schedule, evaluated on independent complete answers."""
import argparse, gc, sys
from pathlib import Path
import torch
import experiment as e
import factor_model as fm
import factor_data as fd
import factor_eval as fe
import windows
import train
import verify_cost
import prefix_objective
from probe_bank import lexicon

def evaluate(root,spec,bank):
    dest=root/'evaluation'
    dest.mkdir(exist_ok=True)
    lex=lexicon().tolist()
    fit=sorted(bank.train,key=lambda x:fd.digest(['checktrain',x]))[:32]
    for step in [0,*reversed(spec['checkpoints'])]:
        label=f'B-{step}' if step else 'base'
        if step:
            model,rec=fe.restore(root,'B',step,spec)
            h=rec['sha256']
        else:
            model=e.model_base()
            h=e.bench.locked_draft('incoai')[1]
        for cohort,ids in [('dev',bank.dev),('training',fit)]:
            out=dest/f'{label}-{cohort}.json'
            meta=dict(checkpoint=h,step=step,arm='B' if step else 'base',bank=bank.meta,protocol=fd.digest(spec),cohort=cohort)
            if out.exists():
                v=e.read(out)
                assert all(v[k]==val for k,val in meta.items()) and v['sha256']==fd.digest(v['rows'])
            else:fe.assess(model,bank,ids,lex,out,meta)
        del model
        gc.collect()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--bank',default='stage2400')
    p.add_argument('--tag',required=True)
    p.add_argument('--steps',type=int,default=6400)
    p.add_argument('--width',type=int,default=24)
    p.add_argument('--batch',type=int,default=4)
    p.add_argument('--lr',type=float,default=1e-5)
    p.add_argument('--seed',type=int,default=719)
    p.add_argument('--multiplier',type=float,default=1.)
    p.add_argument('--match',default='window2400-01')
    p.add_argument('--save',type=int,nargs='+',default=[400,800,1600,3200,4800,6400])
    a=p.parse_args()
    assert a.steps>=max(a.save) and min(a.save)>0 and a.steps in a.save
    assert e.sha(e.BIND)==e.BIND_SHA and e.sha(e.BASE/'model.safetensors')==e.bench.locked_draft('incoai')[1]
    bank=fd.Bank(e.D/a.bank)
    ref=e.D/'factor'/a.match
    old=e.read(ref/'protocol.json')
    assert old['bank_receipt']==bank.meta and old['seed']==a.seed
    cal=windows.calibration(bank,a.width)
    assert cal['rows']==old['cal']['rows'] and abs(cal['ratio']/old['cal']['ratio']-1)<.0001
    plan=windows.window(bank,a.seed,a.steps,a.batch,a.width)
    assert fd.digest(plan[:old['steps']])==old['schedule']['sha256']
    root=e.D/'factor'/a.tag
    root.mkdir(exist_ok=False,parents=True)
    schedule=dict(sha256=fd.digest(plan),anchors=sum(len(v['anchors']) for u in plan for v in u),
                slots=sum(v['slots'] for u in plan for v in u))
    spec=dict(**vars(a),bank_receipt=bank.meta,cal=cal,schedule=schedule,checkpoints=sorted(set(a.save)),
         arms=['B'],terms={'B':a.multiplier*cal['ratio']},torch=str(torch.__version__),gpu=torch.cuda.get_device_name(0),
         code={Path(k).name:e.sha(Path(k)) for k in [__file__,windows.__file__,verify_cost.__file__,
                    prefix_objective.__file__,fm.__file__,fd.__file__,e.__file__,train.__file__]})
    e.atomic_json(root/'protocol.json',spec)
    e.atomic_json(root/'schedule.json',plan)
    gc.collect()
    torch.cuda.empty_cache()
    windows.run(bank,root,'B',spec['terms']['B'],plan,spec)
    gc.collect()
    torch.cuda.empty_cache()
    evaluate(root,spec,bank)
    print('complete',a.tag,flush=True)

if __name__=='__main__':main()
