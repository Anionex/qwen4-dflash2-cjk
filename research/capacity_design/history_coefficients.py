"""Reconstruct the training-only affine readout for every legal prefix, never using dev in the solve."""
import argparse
import json
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import load_file,save_file
from history_fit import normalize,sha


def read(p):return json.loads(p.read_bytes())


def main():
    p=argparse.ArgumentParser()
    p.add_argument('src',type=Path)
    p.add_argument('dest',type=Path)
    a=p.parse_args()
    torch.set_num_threads(7)
    a.dest.mkdir(exist_ok=False)
    rec=read(a.src/'receipt.json')
    stage=a.src.parent/'stage2400'
    prior=a.src.parent/'history-layers01'
    fit=read(prior/'fit.json')
    obs=read(prior/'discrete.json')
    assert sha(a.src/'receipt.json')==fit['receipt'] and sha(prior/'fit.json')==obs['fit']
    assert sha(prior/'predictions.safetensors')==fit['predictions']
    assert sha(a.src/'vectors.safetensors')==rec['features']
    assert sha(stage/'train.jsonl')==rec['bank']['train']['hash']
    assert sha(stage/'valid.jsonl')==rec['bank']['valid']['hash']
    rows={r['id']:r for s in ['train','valid'] for r in map(json.loads,(stage/(s+'.jsonl')).open())}
    b=load_file(a.src/'vectors.safetensors')
    n,m,t=rec['counts']
    order=torch.argsort(b['group'],stable=True)
    raw=torch.empty_like(b['late'])
    start=0
    for j,r in enumerate(rec['index']):
        part=slice(start,start+r['n'])
        assert bool((b['example'][part]==j).all()) and bool((b['group'][part]==r['part']).all())
        d=rows[r['id']]
        path=stage/d['path']
        assert sha(path)==d['feature_sha256'] and d['input_sha256']==r['input_hash']
        ax=torch.tensor(r['offsets'])+d['prompt_tokens']
        with safe_open(path,framework='pt',device='cpu') as f:
            assert json.loads(f.metadata()['tap_ids'])==[19,23,27,31,35]
            assert torch.equal(f.get_tensor('input_ids')[ax],b['prev'][part])
            raw[part]=f.get_tensor('hidden_states')[ax-1,-2048:]
        start+=r['n']
    assert start==n+m+t and (b['group'][order[:n]]==0).all() and (b['group'][order[n:]]!=0).all()
    x=normalize(b['late'][order])
    z=normalize(raw[order])
    y=normalize(b['teacher'][order])-x
    centers=[v[:n].mean(0) for v in (x,z,y)]
    x-=centers[0]
    z-=centers[1]
    y-=centers[2]
    X=torch.cat((x,z),1)
    gram=(X[:n].T@X[:n]).double()/n
    rhs=(X[:n].T@y[:n]).double()/n
    best=max(obs['records'],key=lambda k:max(j[1][0] for j in obs['records'][k]['grid']))
    assert best=='draft_plus_layer_35'
    lam=fit['profiles'][best]['lam']
    alpha=obs['records'][best]['selected']
    assert (lam,alpha)==(.01,.25)
    gram.diagonal().add_(gram.diag().mean()*lam)
    w=torch.cholesky_solve(rhs,torch.linalg.cholesky(gram)).float()
    with safe_open(prior/'predictions.safetensors',framework='pt',device='cpu') as f:
        original=f.get_tensor(best)
    replay=X[n:]@w+centers[2]
    err=float((replay-original).abs().max())
    assert err<1e-5,err
    dst=a.dest/'linear.safetensors'
    save_file(dict(w=w.contiguous(),x=centers[0],z=centers[1],y=centers[2]),dst)
    meta=dict(writer=sha(Path(__file__)),receipt=fit['receipt'],fit=obs['fit'],decisions=sha(prior/'discrete.json'),
              key=best,lam=lam,alpha=alpha,max_error=err,params=sha(dst),n=n)
    (a.dest/'fit.json').write_text(json.dumps(meta,indent=2)+'\n')
    print('complete',meta,flush=True)


if __name__=='__main__':main()
