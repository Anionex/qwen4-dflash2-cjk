"""Repeat the complete tiled experiment with only the public initialization changed."""
from pathlib import Path
from unittest.mock import patch
import argparse
import gc
import time
import torch
import experiment as e
import factor_data as fd
import factor_eval as fe
import factor_model as fm
import mixed_windows
import windows
from long_schedule import evaluate
from probe_bank import lexicon


def wait_room(mib):
    while torch.cuda.mem_get_info()[0]<mib*2**20:
        time.sleep(8)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--tag',default='full9600-radix')
    p.add_argument('--room',action='store_true')
    a=p.parse_args()
    old=e.D/'factor/full9600-tile'
    base=e.read(old/'protocol.json')
    plan=e.read(old/'schedule.json')
    assert fd.digest(plan)==base['schedule']['sha256']=='d8972f304137d3856835f7ef36f85ba43b808a39dd94df9b00c9b2d44f21584c'
    for k,h in base['code'].items():assert e.sha(Path(__file__).with_name(k))==h,k
    assert base['placement']=='tile' and base['schedule']['anchors']==921600
    assert base['steps']==9600 and base['checkpoints']==[2400,4800,7200,9600]
    source=Path('models/original')
    assert e.sha(e.BIND)==e.BIND_SHA
    original=e.bench.locked_draft('original')[1]
    assert e.sha(source/'model.safetensors')==original
    assert e.sha(e.BASE/'model.safetensors')==e.bench.locked_draft('incoai')[1]
    left,right=[e.read(q/'config.json') for q in (source,e.BASE)]
    assert all(left.get(k)==right.get(k) for k in left.keys()|right.keys())
    spec=dict(base,tag=a.tag,initialization='original',initial_weights=original,
              initial_revision=e.LOCK['original']['revision'],matched_full=fd.digest(base),
              common_reference='incoai',code=dict(base['code']))
    spec['code'][Path(__file__).name]=e.sha(Path(__file__))
    folder=e.D/'factor'/a.tag
    folder.mkdir(exist_ok=False)
    e.atomic_json(folder/'protocol.json',spec)
    e.atomic_json(folder/'schedule.json',plan)
    print('pinned',fd.digest(spec),original,'validating full input bank',flush=True)
    prior=e.read(e.D/'factor'/base['reference']/'protocol.json')
    bank=mixed_windows.combine(base['extra'],prior)
    assert bank.meta==base['bank_receipt']
    assert {v['id'] for b in plan for v in b}==set(bank.train)
    assert not set(bank.train).intersection(bank.dev+bank.calibration)
    if a.room:wait_room(10500)
    dest=folder/'evaluation'
    dest.mkdir(exist_ok=False)
    fit=sorted(bank.train,key=lambda x:fd.digest(['checktrain',x]))[:32]
    lex=lexicon().tolist()
    with patch.object(e,'BASE',source):
        m=fm.model().eval().requires_grad_(False)
        for cohort,ids in [('dev',bank.dev),('training',fit)]:
            meta=dict(checkpoint=original,step=0,arm='original',bank=bank.meta,protocol=fd.digest(spec),cohort=cohort)
            fe.assess(m,bank,ids,lex,dest/f'original-{cohort}.json',meta)
        del m
        gc.collect()
        torch.cuda.empty_cache()
        print('initial replay complete, waiting for training memory',flush=True)
        if a.room:wait_room(36000)
        # Match IncoAI's calibrated loss weight, without re-calibrating on RadixArk.
        assert e.BASE==source
        print('starting',a.tag,'from',e.BASE,'coefficient',spec['terms']['B'],flush=True)
        windows.run(bank,folder,'B',spec['terms']['B'],plan,spec)
    gc.collect()
    torch.cuda.empty_cache()
    # Also replay IncoAI as the common reference used by every other run.
    assert e.BASE==Path('models/incoai')
    evaluate(folder,spec,bank)
    print('complete',a.tag,flush=True)


if __name__=='__main__':main()
