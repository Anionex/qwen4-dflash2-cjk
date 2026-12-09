"""Audit whether a better linear readout also improves the discrete first decision."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file
from history_fit import sha


def read(p):return json.loads(p.read_bytes())


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('src',type=Path)
    p.add_argument('fit',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    torch.set_num_threads(8)
    proof=read(a.src/'receipt.json')
    fit=read(a.fit/'fit.json')
    standard=sha(Path(__file__).with_name('history_fit.py'))
    if 'normalization' in fit:
        assert fit['driver']==sha(Path(__file__).with_name('history_layers.py')) and fit['normalization']==standard
    else:assert fit['driver']==standard
    assert fit['receipt']==sha(a.src/'receipt.json')
    assert sha(a.src/'vectors.safetensors')==proof['features']
    assert sha(a.fit/'predictions.safetensors')==fit['predictions']
    assert sha(Path('work/bindings.safetensors'))==proof['bank']['bindings']
    assert sha(Path('models/incoai/model.safetensors'))==proof['model']
    with safe_open('work/bindings.safetensors',framework='pt',device='cpu') as book:
        lm=book.get_tensor('lm_head')
    with safe_open('models/incoai/model.safetensors',framework='pt',device='cpu') as book:
        embed=book.get_tensor('candidate_selector.predecessor_codebook')
        codes=book.get_tensor('candidate_selector.successor_codebook')
        proj=book.get_tensor('candidate_selector.hidden_projection.weight')
    b=load_file(a.src/'vectors.safetensors')
    order=torch.argsort(b['group'],stable=True)
    assert fit['ordering']==hashlib.sha256(order.contiguous().numpy().tobytes()).hexdigest()
    n,m,t=fit['split']
    tail=order[n:]
    assert bool((b['group'][tail[:m]]==1).all()) and bool((b['group'][tail[m:]]==2).all())
    hidden=b['late'][tail]
    scale=hidden.float().square().mean(1,keepdim=True).sqrt()
    labels=b['target'][tail]
    prev=b['prev'][tail]
    ans=b['example'][tail]
    directions=load_file(a.fit/'predictions.safetensors')
    start=time.monotonic()
    def decide(j,correction=None,gain=0.):
        outcomes=[]
        for k in j.split(240):
            h=hidden[k] if gain==0. else (hidden[k].float()+gain*scale[k]*correction[k]).bfloat16()
            z=F.linear(h,lm).float()
            v,ids=z.topk(16,-1)
            context=embed[prev[k]]*F.linear(h,proj)
            score=v+torch.einsum('br,bkr->bk',context,codes[ids])
            chosen=ids.gather(1,score.argmax(1,keepdim=True)).view(-1)
            good=ids==labels[k,None]
            outcomes.append(torch.stack([chosen==labels[k],good[:,0],good.any(-1)],1))
            del z
        return torch.cat(outcomes)
    tune=torch.arange(m)
    dev=torch.arange(m,m+t)
    base=decide(torch.arange(m+t))
    def pack(x):return (x.to(torch.uint8).contiguous().numpy().tobytes().hex())
    result={}
    print('baseline',base[:m].sum(0).tolist(),base[m:].sum(0).tolist(),flush=True)
    for name in fit['profiles']:
        correction=directions[name]
        assert correction.shape==hidden.shape and torch.isfinite(correction).all()
        scores=[(0.,base[:m].sum(0).tolist())]
        for gain in [.0625,.125,.25,.5,.75,1.]:
            scores.append((gain,decide(tune,correction,gain).sum(0).tolist()))
        # The first tie wins. Zero is an eligible training-pool choice.
        strength=max(scores,key=lambda v:v[1][0])[0]
        actual=decide(dev,correction,strength) if strength else base[m:]
        # A fixed positive dose gives an interpretable paired effect if zero wins.
        fixed=decide(dev,correction,.25) if strength!=.25 else actual
        result[name]=dict(grid=scores,selected=strength,dev=pack(actual),fixed_quarter=pack(fixed))
        print(name,strength,actual.sum(0).tolist(),fixed.sum(0).tolist(),round(time.monotonic()-start,1),flush=True)
    meta=dict(fit=sha(a.fit/'fit.json'),writer=sha(Path(__file__)),records=result,
              columns=['selected','unary','covered'],base=pack(base[m:]),answers=ans[m:].tolist(),
              cpu=str(torch.__version__),dtype=str(lm.dtype),tune=m,dev=t)
    with a.out.open('x') as f:json.dump(meta,f,allow_nan=False)
    print('complete',flush=True)


if __name__=='__main__':main()
