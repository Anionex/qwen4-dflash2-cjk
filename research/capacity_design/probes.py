"""Residual readout probes. These diagnostic heads are never exported for serving."""
import argparse, hashlib, math, json, time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from probe_bank import DIR
from fit import rank_terms
import experiment as e

NAMES={'P1':'late','P2':'late','P3':'fused','P3b':'early'}
GROUPS=('fit','same','source')
def normalized(x):return F.normalize(x.float(),dim=-1)*math.sqrt(x.shape[-1])

class Readout(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.source=NAMES[arm]
        if arm=='P1':
            self.layer=nn.Linear(2048,2048,bias=False)
            nn.init.zeros_(self.layer.weight)
        else:
            self.layer=nn.Sequential(nn.Linear(2048,1024,bias=False),nn.GELU(),
                                     nn.Linear(1024,2048,bias=False))
            nn.init.zeros_(self.layer[-1].weight)
        assert sum(p.numel() for p in self.parameters())==4194304
    def forward(self,b,j):
        late=b['late'][j].float()
        scale=late.square().mean(-1,keepdim=True).sqrt()
        x=normalized(b[self.source][j])
        return (late+scale*self.layer(x)).bfloat16()

def load():
    meta=e.read(DIR/'readouts.json')
    assert meta['archive']==e.sha(DIR/'readouts.safetensors') and meta['split']==e.PLAN_SHA
    data=load_file(DIR/'readouts.safetensors',device='cuda')
    assert all(x.device.type=='cuda' and torch.isfinite(x).all() for x in data.values())
    return data,meta

@torch.no_grad()
def evaluate(m,b,head,idx):
    vals=[]
    for j in idx.split(96):
        x=head(b,j) if head is not None else b['late'][j]
        z=m.compute_logits(x)
        y=b['truth'][j]
        t=m.lm_head(b['teacher'][j]).float()
        assert torch.equal(t.argmax(-1),y)
        lp=t.log_softmax(-1)
        lq=z.log_softmax(-1)
        top=z.topk(16,-1)
        sel=m.candidate_selector.score_candidates(candidate_ids=top.indices,unary_logits=top.values,
            hidden_states=x,predecessor_ids=b['prev'][j])
        pick=top.indices.gather(-1,sel.argmax(-1,keepdim=True)).flatten()
        vals.append(dict(idx=j,hit=pick==y,raw=top.indices[:,0]==y,coverage=(top.indices==y[:,None]).any(-1),
            nll=-lq.gather(1,y[:,None]).flatten(),kl=(lp.exp()*(lp-lq)).sum(1),
            gap=z.gather(1,y[:,None]).flatten()-torch.where(top.indices[:,0]==y,top.values[:,1],top.values[:,0])))
    return e.join(vals)

def profiles(b,d,base):
    idx=d['idx']
    assert torch.equal(idx,base['idx'])
    result={}
    for n,split in enumerate(GROUPS):
        j=b['group'][idx]==n
        for kind,sub in [('all',j),('seen',j&b['seen_label'][idx]),('unseen',j&~b['seen_label'][idx])]:
            if not sub.any():continue
            a=base['hit'][sub]
            t=d['hit'][sub]
            result[split+'_'+kind]=dict(n=int(sub.sum()),answers=int(b['answer'][idx[sub]].unique().numel()),
                gains=int((~a&t).sum()),losses=int((a&~t).sum()),
                **{k:float(v[sub].double().mean()) for k,v in d.items() if k!='idx'})
    return result

def refit(m,b,train_ids,eval_ids,ref,arm,seed,shuffled,rate,epochs,dest):
    torch.manual_seed(seed)
    head=Readout(arm).cuda()
    device=train_ids.device
    with torch.no_grad():assert torch.equal(head(b,train_ids[:24]),b['late'][train_ids[:24]])
    opt=torch.optim.AdamW(head.parameters(),lr=rate,weight_decay=0.,fused=True)
    labels=train_ids
    if shuffled:
        # Each answer's targets move as a contiguous block, preserving all label counts.
        labels=train_ids.roll(len(train_ids)//2)
        assert (b['answer'][labels]!=b['answer'][train_ids]).all()
    rand=torch.Generator().manual_seed(seed)
    tag=f'{arm}-s{seed}-'+('permuted' if shuffled else 'paired')
    log=[]
    start=time.monotonic()
    for epoch in range(1,epochs+1):
        stats=[]
        for perm in torch.randperm(len(train_ids),generator=rand).cuda().split(96):
            j=train_ids[perm]
            k=labels[perm]
            y=b['truth'][k]
            opt.zero_grad(set_to_none=True)
            x=head(b,j)
            z=m.compute_logits(x)
            rank,joint=rank_terms(m,z,x,y,b['prev'][j])
            lp=m.lm_head(b['teacher'][k]).float().log_softmax(-1)
            kl=(lp.exp()*(lp-z.log_softmax(-1))).sum(-1)
            loss=(kl+(rank+joint)*.5).mean()
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            stats.append(torch.stack([loss.detach(),norm]))
        metrics=dict(epoch=epoch,loss_norm=torch.stack(stats).mean(0).tolist(),seconds=time.monotonic()-start)
        if epoch in (1,3,epochs):
            d=evaluate(m,b,head,eval_ids)
            summary=profiles(b,d,ref)
            metrics['groups']=summary
            print(tag,epoch,[(k,round(summary[k+'_all']['hit'],4),summary[k+'_all']['gains']-
                summary[k+'_all']['losses']) for k in GROUPS],round(metrics['seconds'],1),flush=True)
            e.save(dest/(tag+f'-e{epoch}.safetensors'),d)
            e.save(dest/(tag+'-latest.safetensors'),head.state_dict())
        log.append(metrics)
        e.atomic_json(dest/(tag+'.json'),dict(seed=seed,shuffled=shuffled,arm=arm,rate=rate,epochs=epochs,
            name=tag,n=len(train_ids),trace=log))
    return log

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--tag',required=True)
    p.add_argument('--epochs',type=int,default=8)
    p.add_argument('--rate',type=float,default=3e-4)
    p.add_argument('--seeds',type=int,nargs='+',default=[719])
    a=p.parse_args()
    dest=DIR/a.tag
    dest.mkdir(exist_ok=False)
    m=e.model_base()
    b,meta=load()
    train_ids=torch.where((b['group']==0)&b['focus'])[0]
    eval_ids=torch.where(b['focus'])[0]
    b['seen_label']=torch.isin(b['truth'],b['truth'][train_ids])
    ref=evaluate(m,b,None,eval_ids)
    e.save(dest/'P0.safetensors',ref)
    baseline=profiles(b,ref,ref)
    print('P0',[(k,v['n'],round(v['hit'],4)) for k,v in baseline.items()],flush=True)
    e.atomic_json(dest/'plan.json',dict(inputs=meta['archive'],driver=e.sha(Path(__file__)),
                 train=len(train_ids),baseline=baseline,**vars(a)))
    for seed in a.seeds:
        for shuffled in [False,True]:
            for arm in NAMES:
                refit(m,b,train_ids,eval_ids,ref,arm,seed,shuffled,a.rate,a.epochs,dest)
    print('complete',torch.cuda.max_memory_allocated(),flush=True)
if __name__=='__main__':main()
