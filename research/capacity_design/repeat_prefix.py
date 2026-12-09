"""Compare two independently executed, identically scheduled training prefixes."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import torch
from safetensors import safe_open
from history_fit import sha


def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def read(x):return json.loads(x.read_bytes())


def sample(home):
    p=read(home/'protocol.json')
    plan=read(home/'schedule.json')
    end=read(home/'B/final.json')
    assert digest(p)==end['identity'] and p['schedule']['sha256']==digest(plan)==end['schedule']
    path=home/'B/progress.jsonl'
    assert end['log']==sha(path)
    logs=list(map(json.loads,path.read_text().splitlines()))[:800]
    assert [v['step'] for v in logs]==list(range(1,801))
    ck=home/'B/step-0800.safetensors'
    assert sha(ck)==logs[-1]['sha256']==next(x['sha256'] for x in end['checkpoints'] if x['step']==800)
    return p,plan[:800],logs,ck


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('out',type=Path)
    a=parser.parse_args()
    torch.set_num_threads(4)
    left,right='mixed1200-C','sparse1200-warm'
    p,plan,u,x=sample(a.root/left)
    q,other,v,y=sample(a.root/right)
    assert plan==other
    controls=('seed','width','batch','steps','lr','terms','cal','bank_receipt','torch','gpu')
    assert all(p[k]==q[k] for k in controls)
    assert all(q['code'][f]==h for f,h in p['code'].items())
    delta={k:next((i+1 for i in range(800) if u[i][k]!=v[i][k]),None)
           for k in ('lr','anchors','tokens','loss','norm','accepted','rate')}
    assert all(delta[k] is None for k in ('lr','anchors','tokens'))
    counts={}
    with safe_open(x,framework='pt',device='cpu') as s,safe_open(y,framework='pt',device='cpu') as t:
        assert set(s.keys())==set(t.keys())
        for k in s.keys():
            old,new=s.get_tensor(k),t.get_tensor(k)
            assert old.dtype==new.dtype==torch.bfloat16 and old.shape==new.shape
            def norm2(z):return float(z.double().square().sum())
            counts[k]=dict(n=old.numel(),changed=int((old.view(torch.int16)!=new.view(torch.int16)).sum()),
                           left_norm2=norm2(old),diff_norm2=norm2(old.float()-new.float()))
    totals=dict(tensors=len(counts),changed_tensors=sum(bool(w['changed']) for w in counts.values()),
                changed=sum(w['changed'] for w in counts.values()),n=sum(w['n'] for w in counts.values()),
                relative_norm=math.sqrt(sum(w['diff_norm2'] for w in counts.values())/sum(w['left_norm2'] for w in counts.values())))
    result=dict(writer=sha(Path(__file__)),left=left,right=right,training=[digest(p),digest(q)],controls=controls,
                schedule=digest(plan),step=800,checkpoint=[u[-1]['sha256'],v[-1]['sha256']],
                first_log_difference=delta,totals=totals,per_tensor=counts)
    with a.out.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False)
    print('complete',delta,totals,flush=True)


if __name__=='__main__':main()
