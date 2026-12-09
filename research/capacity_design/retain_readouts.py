"""Replay diagnostic heads on all eligible first proposals and control their scale."""
import argparse, time
from pathlib import Path
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
import experiment as e
from probes import load, DIR, Readout, GROUPS, NAMES, evaluate

def probe(head,alpha):
    def apply(b,j):
        h=b['late'][j].float()
        return torch.lerp(h,head(b,j).float(),alpha).bfloat16()
    return apply

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--tag',required=True)
    p.add_argument('--seeds',nargs='+',type=int,default=[719,2026,3457])
    p.add_argument('--rate',type=float,default=.0003)
    p.add_argument('--epochs',type=int,default=1)
    a=p.parse_args()
    dest=DIR/a.tag
    dest.mkdir(exist_ok=False)
    b,meta=load()
    m=e.model_base()
    eval_ids=torch.where(b['group']!=0)[0]
    fit=torch.where((b['group']==0)&b['focus'])[0]
    ref=evaluate(m,b,None,eval_ids)
    e.save(dest/'base.safetensors',ref)
    e.atomic_json(dest/'plan.json',dict(**vars(a),writer=e.sha(Path(__file__)),bank=meta['archive']))
    from probes import refit
    eval_focus=torch.where(b['focus'])[0]
    init=evaluate(m,b,None,eval_focus)
    b['seen_label']=torch.isin(b['truth'],b['truth'][fit])
    for seed in a.seeds:
        for arm in NAMES:
            sub=dest/'tune'
            sub.mkdir(exist_ok=True)
            refit(m,b,fit,eval_focus,init,arm,seed,False,a.rate,a.epochs,sub)
            head=Readout(arm).cuda().eval()
            head.load_state_dict(load_file(sub/f'{arm}-s{seed}-paired-latest.safetensors',device='cuda'))
            with torch.no_grad():
                for a1 in [.125,.5,1.]:
                    d=evaluate(m,b,probe(head,a1),eval_ids)
                    changes=d['hit'].int()-ref['hit'].int()
                    f=b['focus'][eval_ids]
                    e.save(dest/f'{arm}-s{seed}-a{a1}.safetensors',d)
                    print('all',seed,arm,a1,'focus',int(changes[f].sum()),'other',int(changes[~f].sum()),
                          'net',int(changes.sum()),'kl',round(float((d['kl']-ref['kl']).mean()),4),flush=True)
    print('complete',flush=True)
if __name__=='__main__':main()
