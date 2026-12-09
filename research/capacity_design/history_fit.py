"""Conditional linear probes on frozen features. All fitting and tuning use training IDs."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from safetensors.torch import load_file,save_file


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def normalize(t):
    t=t.float()
    return t/t.square().mean(-1,keepdim=True).sqrt().clamp_min(1.e-8)


def scramble(history,part,example):
    result=torch.empty_like(history)
    for k in [0,1,2]:
        idx=torch.where(part==k)[0]
        src=idx.roll(len(idx)//2)
        assert (example[idx]!=example[src]).all()
        result[idx]=history[src]
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('src',type=Path)
    p.add_argument('dest',type=Path)
    a=p.parse_args()
    torch.set_num_threads(7)
    start=time.monotonic()
    a.dest.mkdir(exist_ok=False)
    manifest=json.loads((a.src/'receipt.json').read_bytes())
    assert manifest['writer']==sha(Path(__file__).with_name('history_bank.py'))
    vec=a.src/'vectors.safetensors'
    assert sha(vec)==manifest['features'] and manifest['projected_anchor_and_target']
    b=load_file(vec)
    assert torch.bincount(b['example']).tolist()==[v['n'] for v in manifest['index']]
    labels=torch.tensor([r['part'] for r in manifest['index']])
    assert torch.equal(b['group'],labels[b['example']])
    # The first 128 training-pool answers were reserved before feature collection.
    # Order by the recorded split, keeping all positions of each answer together.
    order=torch.argsort(b['group'],stable=True)
    for key,val in b.items():b[key]=val[order]
    part,row=b['group'],b['example']
    assert torch.bincount(part).tolist()==manifest['counts'] and bool((part.diff()>=0).all())
    assert all(len(set(row[part==j].tolist())&set(row[part==k].tolist()))==0 for j,k in [(0,1),(1,2),(0,2)])
    n,m,t=manifest['counts']
    assert n>6000 and m>0 and t==5216
    frames=[normalize(b['late']),normalize(b['fused']),normalize(b['history'])]
    frames.append(scramble(frames[2],part,row))
    # A correction maps the known draft slot towards the unseen teacher readout.
    # Teacher is never part of the design. All centering constants use fit rows.
    y=normalize(b['teacher'])-frames[0]
    mean=y[:n].mean(0)
    target=y-mean
    for x in frames:x.sub_(x[:n].mean(0))
    del b
    cross={}
    rhs=[]
    for i,x in enumerate(frames):
        for j in range(i+1):
            q=(x[:n].T@frames[j][:n]).double()/n
            cross[i,j]=q
            cross[j,i]=q.T
        rhs.append((x[:n].T@target[:n]).double()/n)
        print('features',i,round(time.monotonic()-start,1),flush=True)
    records={}
    pred={}
    baseline=target[n:].double().square().mean(1)
    dev_ids=row[n+m:]-row[n+m:].min()
    def by_answer(loss):
        assert loss.shape==baseline.shape and len(dev_ids)==t
        ans=torch.bincount(dev_ids,weights=loss[m:])
        assert len(ans)==57 and torch.isclose(ans.sum(),loss[m:].sum())
        return ans.tolist()
    candidates={'draft':[0],'draft_fused':[0,1],'draft_history':[0,2],
                'draft_fused_history':[0,1,2],'draft_fused_permuted':[0,1,3]}
    for key,cols in candidates.items():
        x=torch.cat([frames[i][n:] for i in cols],dim=1)
        xtx=torch.cat([torch.cat([cross[i,j] for j in cols],dim=1) for i in cols])
        xty=torch.cat([rhs[i] for i in cols])
        reg=xtx.diag().mean()
        assert 0<reg<=1.01 and torch.isfinite(xty).all()
        values=[]
        for lam in (.01,.1,1.,10.):
            gram=xtx.clone()
            gram.diagonal().add_(reg*lam)
            chol=torch.linalg.cholesky(gram)
            beta=torch.cholesky_solve(xty,chol)
            fitted=x[:m]@beta.float()
            mse=float((target[n:n+m]-fitted).double().square().mean())
            values.append((mse,lam))
        _,lam=min(values)
        gram=xtx.clone()
        gram.diagonal().add_(reg*lam)
        beta=torch.cholesky_solve(xty,torch.linalg.cholesky(gram))
        # Predictions exclude all fit rows and retain the original held-out ordering.
        residual=x@beta.float()
        errors=(target[n:]-residual).double().square().mean(1)
        pred[key]=(residual+mean).contiguous()
        records[key]=dict(grid=values,lam=lam,features=cols,
                         train_holdout_r2=float(1-errors[:m].sum()/baseline[:m].sum()),
                         dev_r2=float(1-errors[m:].sum()/baseline[m:].sum()),
                         dev_sse=by_answer(errors))
        print(key,lam,records[key]['train_holdout_r2'],records[key]['dev_r2'],
              round(time.monotonic()-start,1),flush=True)
    pred['mean']=mean.contiguous()
    dst=a.dest/'predictions.safetensors'
    save_file(pred,dst)
    meta=dict(driver=sha(Path(__file__)),receipt=sha(a.src/'receipt.json'),split=manifest['counts'],
              ordering=hashlib.sha256(order.contiguous().numpy().tobytes()).hexdigest(),
              labels=['draft','fused_a_minus_1','teacher_a_minus_1','permuted_teacher_a_minus_1'],
              predictions=sha(dst),profiles=records,dev_baseline=by_answer(baseline))
    (a.dest/'fit.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    print('complete',flush=True)


if __name__=='__main__':main()
