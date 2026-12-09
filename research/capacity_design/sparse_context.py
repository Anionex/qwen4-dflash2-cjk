"""Run the two low-dose context schedules with identical non-context controls."""
import argparse
import gc
from pathlib import Path
import torch
import experiment as e
import factor_data as fd
import mixed_windows
import sparse_schedule as ss
import train_schedule as ts
import windows
from long_schedule import evaluate


def load(kind):
    d=e.D/'factor'/('mixed1200-'+kind)
    p=e.read(d/'protocol.json')
    plan=e.read(d/'schedule.json')
    assert fd.digest(plan)==p['schedule']['sha256'] and p['context']==kind
    for name,h in p['code'].items():
        assert e.sha(Path(__file__).with_name(name))==h,name
    return p,plan


def train(bank, spec, plan):
    folder=e.D/'factor'/spec['tag']
    folder.mkdir(exist_ok=False)
    e.atomic_json(folder/'protocol.json',spec)
    e.atomic_json(folder/'schedule.json',plan)
    print('training',spec['tag'],spec['schedule']['groups']['all'],flush=True)
    windows.run(bank,folder,'B',spec['terms']['B'],plan,spec)
    gc.collect()
    torch.cuda.empty_cache()
    evaluate(folder,spec,bank)
    print('complete',spec['tag'],flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('order',nargs='+',choices=['warm','spread'])
    args=parser.parse_args()
    assert e.sha(e.BIND)==e.BIND_SHA and e.sha(e.BASE/'model.safetensors')==e.bench.locked_draft('incoai')[1]
    a,short=load('B')
    b,mixed=load('C')
    assert all(a[k]==b[k] for k in ('bank','extra','bank_receipt','reference','width','lr','seed','batch',
                                   'steps','terms','cal','checkpoints','code'))
    plans,receipt=ss.plans(short,mixed)
    assert receipt['selected_long_updates']==366 and receipt['selected_short_updates']==4434
    old=e.read(e.D/'factor'/a['reference']/'protocol.json')
    bank=mixed_windows.combine(a['extra'],old)
    assert bank.meta==a['bank_receipt']
    for order in args.order:
        plan=plans[order]
        assert set(bank.train)>={v['id'] for batch in plan for v in batch}
        g=ts.summarize(plan)
        assert g['all']['anchors']==460800
        assert all(abs(g[k]['supervised_fraction']-pct/100)<0.001 for k,pct in ts.LANG_WEIGHTS.items())
        schedule=dict(sha256=fd.digest(plan),groups=g,anchors=g['all']['anchors'],
                      slots=g['all']['prediction_slots'],insufficient_response=a['schedule']['insufficient_response'])
        spec=dict(a,tag='sparse1200-'+order,context=order,schedule=schedule,
                  controls=[fd.digest(a),fd.digest(b)],matched_updates=receipt,code=dict(a['code']))
        for f in (Path(__file__),Path(ss.__file__)):
            spec['code'][f.name]=e.sha(f)
        train(bank,spec,plan)
        gc.collect()
        torch.cuda.empty_cache()


if __name__=='__main__':
    main()
