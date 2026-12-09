"""Isolate one feed-forward block, or revert that block in the trained model."""
import argparse
from pathlib import Path
import torch
import experiment as e
from factor_data import Bank,digest
from factor_eval import assess,restore
from module_mix import group
from probe_bank import lexicon


def block(name):
    if group(name)!=2:return None
    if name=='backbone.final_norm.weight':return 'norm'
    return 'layer'+name.split('.')[2]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    a=parser.parse_args()
    src=e.D/'module-mix01'
    prior=e.read(src/'protocol.json')
    assert e.sha(Path(__file__).with_name('module_mix.py'))==prior['writer']
    model=e.model_base()
    root=e.D/'factor'/prior['tag']
    spec=e.read(root/'protocol.json')
    assert digest(spec)==prior['training'] and prior['base']==e.bench.locked_draft('incoai')[1]
    bank=Bank(e.D/spec['bank'])
    assert bank.meta==spec['bank_receipt']
    trained,proof=restore(root,'B',prior['step'],spec)
    assert proof['sha256']==prior['model']
    before={k:v.detach().clone() for k,v in model.state_dict().items()}
    after=trained.state_dict()
    assert before.keys()==after.keys()==prior['groups'].keys()
    parts={k:block(k) for k in before}
    labels=sorted({v for v in parts.values() if v})
    assert labels==['layer0','layer1','layer2','layer3','layer4','norm']
    fit=sorted(bank.train,key=lambda k:digest(['checktrain',k]))[:32]
    assert digest(fit)==prior['fit'] and digest(bank.dev)==prior['dev']
    manifest=dict(parent=digest(prior),writer=e.sha(Path(__file__)),parts=parts,labels=labels)
    a.out.mkdir(exist_ok=False)
    e.atomic_json(a.out/'protocol.json',manifest)
    lex=lexicon().tolist()
    for label in reversed(labels):
        for side in ('only','revert'):
            selected={k:(after if ((part==label)==(side=='only')) else before)[k] for k,part in parts.items()}
            model.load_state_dict(selected,strict=True)
            assert all(torch.equal(t,selected[k]) for k,t in model.state_dict().items())
            for phase,ids in [('dev',bank.dev),('training',fit)]:
                meta=dict(protocol=digest(manifest),cohort=phase,group=label,direction=side)
                assess(model,bank,ids,lex,a.out/(label+'-'+side+'-'+phase+'.json'),meta)
    print('complete',flush=True)


if __name__=='__main__':main()
