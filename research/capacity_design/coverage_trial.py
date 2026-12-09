"""Change only window offsets in a registered training schedule."""
import argparse,gc,math
from pathlib import Path
import torch
import experiment as e
import factor_data as fd
import windows, mixed_windows, anchor_coverage
from long_schedule import evaluate
import train_schedule as ts

def reassign(bank,plan,spec):
    draws=anchor_coverage.Coverage(spec['seed'])
    seen=set()
    target=set()
    out={}
    for step,visits in enumerate(plan,1):
        for v in visits:
            row=bank.records[v['id']]
            first=row.length-row.supervised
            n=len(v['anchors'])
            v['anchors']=draws.draw(row.id,first,row.supervised,n)
            slots=sum(min(7,row.length-a-1) for a in v['anchors'])
            v['slots']=slots
            if 'prediction_slots' in v:v['prediction_slots']=slots
            for a in v['anchors']:
                seen.add((row.id,a))
                for pos in range(a+1,min(a+8,row.length)):
                    target.add((row.id,pos))
        if step in spec['checkpoints']:out[str(step)]=dict(anchors=len(seen),targets=len(target))
    print('distinct',out,flush=True)
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--match',required=True)
    p.add_argument('--tag',required=True)
    p.add_argument('--save',nargs='+',type=int,required=True)
    a=p.parse_args()
    parent=e.D/'factor'/a.match
    reference=e.read(parent/'protocol.json')
    assert reference['arms']==['B'] and reference['tag']==a.match
    assert reference['steps']==max(a.save) and set(a.save)<=set(reference['checkpoints'])
    assert e.sha(e.BIND)==e.BIND_SHA and e.sha(e.BASE/'model.safetensors')==e.bench.locked_draft('incoai')[1]
    for name,h in reference['code'].items():assert e.sha(Path(__file__).parent/name)==h,name
    if reference['bank']=='stage2640-all':
        old=e.read(e.D/'factor'/reference['reference']/'protocol.json')
        bank=mixed_windows.combine(reference['extra'],old)
    else:bank=fd.Bank(e.D/reference['bank'])
    assert bank.meta==reference['bank_receipt']
    plan=e.read(parent/'schedule.json')
    assert fd.digest(plan)==reference['schedule']['sha256']
    assert not set(bank.calibration+bank.dev)&{v['id'] for step in plan for v in step}
    identity=lambda:fd.digest([[{k:y for k,y in v.items() if k not in ('slots','prediction_slots','anchors')}
                               |dict(n=len(v['anchors'])) for v in update] for update in plan])
    visit_sha=identity()
    distinct=reassign(bank,plan,reference)
    assert identity()==visit_sha
    schedule=dict(sha256=fd.digest(plan),anchors=sum(len(v['anchors']) for u in plan for v in u),
                  slots=sum(v['slots'] for u in plan for v in u))
    if 'groups' in reference['schedule']:schedule['groups']=ts.summarize(plan)
    assert schedule['anchors']==reference['schedule']['anchors']
    cal=windows.calibration(bank,reference['width'])
    assert cal['rows']==reference['cal']['rows'] and math.isclose(cal['ratio'],reference['cal']['ratio'],rel_tol=1.e-4)
    spec=dict(reference,tag=a.tag,match=a.match,save=a.save,checkpoints=sorted(a.save),schedule=schedule,
              matched=fd.digest(reference),identical_visits=visit_sha,distinct=distinct,code=dict(reference['code']))
    for path in [Path(__file__),Path(anchor_coverage.__file__)]:spec['code'][path.name]=e.sha(path)
    root=e.D/'factor'/a.tag
    root.mkdir(exist_ok=False)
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
