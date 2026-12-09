"""Dimension-matched controls for the already captured layer outputs at a-1."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import load_file,save_file
from history_fit import sha,normalize


def main():
    p=argparse.ArgumentParser()
    p.add_argument('src',type=Path)
    p.add_argument('dest',type=Path)
    a=p.parse_args()
    torch.set_num_threads(7)
    stage=a.src.parent/'stage2400'
    manifest=json.loads((a.src/'receipt.json').read_bytes())
    assert manifest['writer']==sha(Path(__file__).with_name('history_bank.py'))
    assert manifest['features']==sha(a.src/'vectors.safetensors')
    assert manifest['bank']==json.loads((stage/'stage.json').read_bytes())
    a.dest.mkdir(exist_ok=False)
    start=time.monotonic()
    rows={}
    for phase in ['train','valid']:
        path=stage/(phase+'.jsonl')
        assert sha(path)==manifest['bank'][phase]['hash']
        rows.update({r['id']:r for r in map(json.loads,path.open())})
    b=load_file(a.src/'vectors.safetensors')
    order=torch.argsort(b['group'],stable=True)
    n,m,t=manifest['counts']
    assert [n,m,t]==torch.bincount(b['group']).tolist()
    layers=[19,23,27,31,35]
    raw=torch.empty((n+m+t,len(layers),2048),dtype=torch.bfloat16)
    count=0
    for k,record in enumerate(manifest['index']):
        r=rows[record['id']]
        assert r['input_sha256']==record['input_hash']
        path=stage/r['path']
        assert sha(path)==r['feature_sha256']
        block=slice(count,count+record['n'])
        locations=torch.tensor(record['offsets'])+r['prompt_tokens']
        assert bool((b['example'][block]==k).all()) and bool((b['group'][block]==record['part']).all())
        with safe_open(path,framework='pt',device='cpu') as f:
            meta=f.metadata()
            assert json.loads(meta['tap_ids'])==layers and meta['input_sha256']==r['input_sha256']
            assert meta['recipe']==r['recipe'] and meta['positions']=='0..length-1'
            ids=f.get_tensor('input_ids')
            assert torch.equal(ids[locations],b['prev'][block]) and torch.equal(ids[locations+1],b['target'][block])
            raw[block]=f.get_tensor('hidden_states')[locations-1].view(-1,5,2048)
        count+=record['n']
    assert count==len(raw)
    print('captured',count,round(time.monotonic()-start,1),flush=True)
    first=normalize(b['late'][order])
    y=normalize(b['teacher'][order])-first
    ids=b['example'][order[n+m:]]
    ids=ids-ids.min()
    mean=y[:n].mean(0)
    first.sub_(first[:n].mean(0))
    target=y-mean
    baseline=target[n:].double().square().mean(1)
    profiles={}
    out={}
    for j,name in enumerate(layers):
        other=normalize(raw[order,j])
        other.sub_(other[:n].mean(0))
        design=torch.cat([first,other],1)
        xtx=(design[:n].T@design[:n]).double()/n
        xty=(design[:n].T@target[:n]).double()/n
        reg=xtx.diag().mean()
        values=[]
        solutions=[]
        for lam in [.01,.1,1.,10.]:
            g=xtx.clone()
            g.diagonal().add_(reg*lam)
            beta=torch.cholesky_solve(xty,torch.linalg.cholesky(g))
            error=(target[n:n+m]-design[n:n+m]@beta.float()).double().square().mean()
            values.append((float(error),lam))
            solutions.append(beta.float())
        index=values.index(min(values))
        res=design[n:]@solutions[index]
        errors=(target[n:]-res).double().square().mean(1)
        key='draft_plus_layer_'+str(name)
        out[key]=(res+mean).contiguous()
        profiles[key]=dict(grid=values,lam=values[index][1],features=['draft',name],
                    train_holdout_r2=float(1-errors[:m].sum()/baseline[:m].sum()),
                    dev_r2=float(1-errors[m:].sum()/baseline[m:].sum()),
                    dev_sse=torch.bincount(ids,weights=errors[m:]).tolist())
        print(key,profiles[key]['lam'],profiles[key]['dev_r2'],round(time.monotonic()-start,1),flush=True)
    dst=a.dest/'predictions.safetensors'
    save_file(out,dst)
    meta=dict(driver=sha(Path(__file__)),receipt=sha(a.src/'receipt.json'),split=manifest['counts'],
              normalization=sha(Path(__file__).with_name('history_fit.py')),
              ordering=hashlib.sha256(order.contiguous().numpy().tobytes()).hexdigest(),
              predictions=sha(dst),profiles=profiles,dev_baseline=torch.bincount(ids,weights=baseline[m:]).tolist())
    (a.dest/'fit.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    print('complete',flush=True)


if __name__=='__main__':main()
