"""Exchange four disjoint groups of BF16 parameters across two frozen drafts."""
from pathlib import Path
import argparse
import torch
import experiment as e
from factor_data import Bank,digest
from factor_eval import assess,restore
from probe_bank import lexicon


GROUPS=['fusion','attention','ffn_and_readout_norm','selector']


def group(name):
    if name.startswith('fusion.'):return 0
    if name.startswith('candidate_selector.'):return 3
    if name=='backbone.final_norm.weight':return 2
    if name.startswith('backbone.layers.'):
        part=name.split('.')[3]
        if part in ('input_layernorm','self_attn','attention_conv'):return 1
        if part in ('mlp','post_attention_layernorm','mlp_conv'):return 2
    raise KeyError(name)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--tag',default='coverage6400-03')
    p.add_argument('--step',type=int,default=4800)
    a=p.parse_args()
    a.out.mkdir(exist_ok=False)
    home=e.D/'factor'/a.tag
    spec=e.read(home/'protocol.json')
    assert spec['bank']=='stage2400' and a.step in spec['checkpoints']
    schedule=e.read(home/'schedule.json')
    assert digest(schedule)==spec['schedule']['sha256']
    bank=Bank(e.D/spec['bank'])
    assert spec['bank_receipt']==bank.meta
    fit=sorted(bank.train,key=lambda x:digest(['checktrain',x]))[:32]
    used={r['id'] for part in schedule[:a.step] for r in part}
    assert used.isdisjoint(bank.dev+bank.calibration) and set(fit)<=used
    model=e.model_base()
    trained,ck=restore(home,'B',a.step,spec)
    old={k:v.detach().clone() for k,v in model.state_dict().items()}
    new=trained.state_dict()
    assert old.keys()==new.keys()
    groups={k:group(k) for k in old}
    sizes=[sum(v.numel() for k,v in old.items() if groups[k]==j) for j in range(4)]
    assert min(sizes)>0 and sum(sizes)==395158784
    assert all(v.dtype==new[k].dtype and v.shape==new[k].shape for k,v in old.items())
    protocol=dict(tag=a.tag,step=a.step,training=digest(spec),model=ck['sha256'],
                  base=e.bench.locked_draft('incoai')[1],groups=groups,names=GROUPS,sizes=sizes,
                  writer=e.sha(Path(__file__)),dev=digest(bank.dev),fit=digest(fit))
    print('tensors',len(old),'sizes',sizes,flush=True)
    e.atomic_json(a.out/'protocol.json',protocol)
    lex=lexicon().tolist()
    order=[0,15,7,8,1,14,2,13,4,11,3,12,5,10,6,9]
    assert sorted(order)==list(range(16))
    for mask in order:
        weights={k:(new[k] if mask&(1<<g) else old[k]) for k,g in groups.items()}
        model.load_state_dict(weights,strict=True)
        assert all(torch.equal(v,weights[k]) for k,v in model.state_dict().items())
        for phase,ids in [('dev',bank.dev),('training',fit)]:
            meta=dict(protocol=digest(protocol),cohort=phase,mask=mask)
            r=assess(model,bank,ids,lex,a.out/f'{mask:02}-{phase}.json',meta)
            if mask in (0,15):
                alias='base' if mask==0 else f'B-{a.step}'
                ref=e.read(home/'evaluation'/f'{alias}-{phase}.json')
                assert ref['checkpoint']==(protocol['base'] if mask==0 else protocol['model'])
                assert ref['protocol']==digest(spec) and ref['sha256']==digest(ref['rows'])
                assert ref['driver']==r['driver'] and ref['ids']==r['ids']
                assert all(x['masks']==y['masks'] and x['fixed']==y['fixed']
                           for x,y in zip(ref['rows'],r['rows'],strict=True))
                print('endpoint',mask,phase,'exact decisions',ref['sha256']==r['sha256'],flush=True)
    print('complete',flush=True)


if __name__=='__main__':main()
