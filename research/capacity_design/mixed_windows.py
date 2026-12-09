"""Matched window budgets with full prefixes and separate, immutable capture indices."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import gc
import torch
import experiment as e
import factor_data as fd
import factor_model as fm
import factor_eval as fe
import windows
import train
import train_schedule as ts
from train_groups import bucket,BUCKETS
from verify_cost import WindowSampler
import verify_cost,prefix_objective
from long_schedule import evaluate

def combine(extra,reference):
    bank=fd.Bank(e.D/'stage2640-all')
    meta=bank.meta.copy()
    assert meta['train']['recipe']==reference['bank_receipt']['train']['recipe']
    assert meta['valid']['recipe']==reference['bank_receipt']['valid']['recipe']
    assert len(bank.dev)==120
    bank.calibration=reference['cal']['rows']
    assert len(bank.calibration)==4 and set(bank.calibration)<=set(bank.groups['train'])
    if extra:
        more=fd.Bank(e.D/extra)
        assert more.meta['valid']==reference['bank_receipt']['valid']
        assert all(more.rows[i]==bank.rows[i] for i in more.dev)
        for key in ('id','input_sha256','prompt_sha256'):
            assert not {r[key] for r in bank.rows.values()}&{more.rows[i][key] for i in more.groups['train']}
        for i in more.groups['train']:
            bank.rows[i]=more.rows[i]
            bank.records[i]=more.records[i]
            bank.groups['train'].append(i)
        meta['additional_training']=more.meta
    bank.train=[x for x in bank.groups['train'] if x not in bank.calibration]
    assert set(bank.train).isdisjoint(bank.dev)
    meta['unified_training_ids']=fd.digest(bank.train)
    bank.meta=meta
    return bank

def make_plan(bank,a):
    # Only the visit order changes within a buffer of at most (batch-1) per bucket.
    pool=[bank.records[k] for k in bank.train if bank.records[k].supervised>a.width]
    stream=ts.controlled_visits(pool,a.context,a.seed)
    sampler=WindowSampler(a.seed)
    pending=defaultdict(list)
    plan=[]
    for row in stream:
        first=row.length-row.supervised
        b=bucket(row.length)
        anchors=sampler.draw(row.id,first,row.supervised,a.width)
        assert len(anchors)==a.width and anchors[0]>=first and anchors[-1]<row.length-1
        slots=sum(min(7,row.length-1-i) for i in anchors)
        pending[b].append(dict(id=row.id,lang=row.lang,bucket=b,input_tokens=row.length,
                 prompt_tokens=first,supervised_tokens=row.supervised,anchors=anchors,slots=slots,
                 prediction_slots=slots))
        if len(pending[b])==a.batch:
            plan.append(pending.pop(b))
            if len(plan)==a.steps:break
    assert len(plan)==a.steps and not set(bank.calibration)&{v['id'] for u in plan for v in u}
    details=ts.summarize(plan)
    totals=details['all']
    assert totals['anchors']==a.steps*a.batch*a.width
    assert totals['supervised_tokens']+totals['prompt_tokens']==totals['input_tokens']
    if a.steps>=800:
        for key,pct in (ts.CONTEXT_WEIGHTS.items() if a.context=='C' else [(BUCKETS[0],100)]):
            assert abs(details[key]['supervised_fraction']-pct/100)<.01
        for key,pct in ts.LANG_WEIGHTS.items():assert abs(details[key]['supervised_fraction']-pct/100)<.01
    return plan,dict(sha256=fd.digest(plan),anchors=totals['anchors'],slots=totals['prediction_slots'],
                     groups=details,insufficient_response=len(bank.train)-len(pool))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--extra',choices=['answers400','answers1200'])
    p.add_argument('--context',choices=['B','C'],required=True)
    p.add_argument('--tag',required=True)
    p.add_argument('--reference',default='window2400-01')
    p.add_argument('--steps',type=int,default=1600)
    p.add_argument('--width',type=int,default=24)
    p.add_argument('--batch',type=int,default=4)
    p.add_argument('--lr',type=float,default=3.e-5)
    p.add_argument('--seed',type=int,default=719)
    p.add_argument('--check',action='store_true')
    p.add_argument('--save',type=int,nargs='+')
    p.add_argument('--multiplier',type=float,default=1.)
    a=p.parse_args()
    assert e.sha(e.BIND)==e.BIND_SHA and e.sha(e.BASE/'model.safetensors')==e.bench.locked_draft('incoai')[1]
    ref=e.read(e.D/'factor'/a.reference/'protocol.json')
    assert a.width==ref['width'] and a.batch==ref['batch'] and a.seed==ref['seed']
    bank=combine(a.extra,ref)
    plan,schedule=make_plan(bank,a)
    print('plan',a.tag,schedule['sha256'],schedule['groups']['all'],flush=True)
    if a.check:return
    cal=windows.calibration(bank,a.width)
    assert cal['rows']==ref['cal']['rows'] and abs(cal['ratio']/ref['cal']['ratio']-1)<1e-4
    root=e.D/'factor'/a.tag
    root.mkdir(exist_ok=False,parents=True)
    save=sorted(set(a.save or [a.steps//2,a.steps]))
    assert min(save)>0 and max(save)==a.steps
    spec=dict(**vars(a),bank='stage2640-all',bank_receipt=bank.meta,cal=cal,schedule=schedule,
        checkpoints=save,arms=['B'],terms={'B':a.multiplier*cal['ratio']},
        torch=str(torch.__version__),gpu=torch.cuda.get_device_name(0),
        code={Path(k).name:e.sha(Path(k)) for k in [__file__,windows.__file__,verify_cost.__file__,
            prefix_objective.__file__,fm.__file__,fd.__file__,fe.__file__,e.__file__,train.__file__,ts.__file__]})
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
