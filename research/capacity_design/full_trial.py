"""Matched tiled versus random windows on the expanded teacher feature bank."""
from pathlib import Path
import argparse
import experiment as e
import factor_data as fd
import mixed_windows
import sparse_context
import train_schedule as ts
import full_pass
import anchor_coverage
import verify_cost
from train_groups import BUCKETS,bucket


def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('arm',choices=('tile','random'))
    arg.add_argument('--check',action='store_true')
    a=arg.parse_args()
    template,_=sparse_context.load('B')
    assert e.sha(e.BIND)==e.BIND_SHA and e.sha(e.BASE/'model.safetensors')==e.bench.locked_draft('incoai')[1]
    parent=e.read(e.D/'factor'/template['reference']/'protocol.json')
    bank=mixed_windows.combine(template['extra'],parent)
    assert bank.meta==template['bank_receipt']
    train={i:bank.records[i] for i in bank.train}
    assert not set(train).intersection(bank.dev+bank.calibration)
    steps=9600
    saves=[2400,4800,7200,9600]
    seed,batch,width=[template[k] for k in ('seed','batch','width')]
    updates,ledger=full_pass.build(train.values(),seed,steps,batch,width,ts.LANG_WEIGHTS,BUCKETS,bucket)
    sampler=(anchor_coverage.Coverage if a.arm=='tile' else verify_cost.WindowSampler)(seed)
    plan,unique=full_pass.assign(updates,train,sampler,width,bucket,saves)
    groups=ts.summarize(plan)
    assert groups['all']['anchors']==steps*batch*width==921600
    assert all(groups[k]['anchors']*100==steps*batch*width*p for k,p in ts.LANG_WEIGHTS.items())
    assert set(train)=={r['id'] for u in plan for r in u}
    schedule=dict(sha256=fd.digest(plan),groups=groups,anchors=groups['all']['anchors'],
                  slots=groups['all']['prediction_slots'])
    assert fd.digest(updates)=='899b43323e2559718cadf2369e8a2d02bc130041edc72f1f72f0bcd9e66b1d75'
    expected={'tile':'d8972f304137d3856835f7ef36f85ba43b808a39dd94df9b00c9b2d44f21584c',
              'random':'eeee15570dbf2f8470fef588205f336d78d569b8d289416793d152a49eb2e406'}
    assert schedule['sha256']==expected[a.arm],schedule['sha256']
    spec=dict(template,steps=steps,save=saves,checkpoints=saves,context='full_pass',
              tag='full9600-'+a.arm,placement=a.arm,tile_inventory=ledger,coverage=unique,
              parent=fd.digest(template),ordered_replies=fd.digest(updates),
              schedule=schedule,code=dict(template['code']))
    for path in (Path(__file__),Path(full_pass.__file__),Path(anchor_coverage.__file__),Path(sparse_context.__file__)):
        spec['code'][path.name]=e.sha(path)
    print(spec['tag'],spec['ordered_replies'],schedule['sha256'],unique['9600'],flush=True)
    if not a.check:sparse_context.train(bank,spec,plan)


if __name__=='__main__':main()
