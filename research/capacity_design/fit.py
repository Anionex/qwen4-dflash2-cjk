"""Matched optimizer baselines for the fixed 576-position constructive experiment."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import time, json, math
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from specforge.losses.position_weights import dpace_weights
from train import runtime_for
import experiment as e
import solve as sv

@torch.no_grad()
def get_teachers(rows,index,b):
    parts=[]
    for i,row in enumerate(rows):
        rec=index[row['id']]
        h=load_file(str(rec.head_path))[e.HEAD_KEY]
        j=b['anchors'][3*i:3*i+3,None].cpu()-(rec.length-rec.supervised-1)+torch.arange(7)
        assert torch.equal(j<len(h),b['mask'][3*i:3*i+3].cpu())
        parts.append(h[j.clamp_max(len(h)-1)])
    t=torch.cat(parts).cuda()
    assert torch.equal(t[:,0],b['teacher'])
    return t

def hidden(m,b,w,j):
    v=F.linear(b['u'][j].reshape(1,-1,6144),w.bfloat16())
    out=m.backbone.layers[-1].mlp_conv.finish(v,b['coeff'][j].reshape(1,-1,2,128))
    return m.backbone.final_norm(b['b'][j]+out.reshape(-1,8,2048))[:,1:]

def rank_terms(m,z,h,y,prev,margin=.5):
    # The 16 strongest other words define the entry boundary and raw winner.
    neg=z.detach().scatter(1,y[:,None],-torch.inf).topk(16,-1).indices
    ids=torch.cat((y[:,None],neg),-1)
    raw=z.gather(-1,ids)
    ranking=.5*(margin+raw[:,[1,16]]-raw[:,:1]).relu().sum(-1)
    scores=m.candidate_selector.score_candidates(candidate_ids=ids,unary_logits=raw,
                hidden_states=h,predecessor_ids=prev)
    joint=(margin+scores[:,1:].amax(1)-scores[:,0]).relu()
    return ranking,joint

def losses(m,b,w,j):
    h=hidden(m,b,w,j)
    z=m.compute_logits(h)
    mask=b['mask'][j]
    x=b['labels'][j].masked_fill(~mask,0)
    prev=b['prev'][j]
    rank,joint=rank_terms(m,z[:,0],h[:,0],x[:,0],prev)
    with torch.no_grad():
        lp=m.lm_head(b['teacher7'][j]).float().log_softmax(-1)
        prob=z.detach().softmax(-1).gather(-1,x.unsqueeze(-1)).squeeze(-1)
        credit=dpace_weights(prob,mask.float(),alpha=.5)*mask
    kl=(lp.exp()*(lp-z.log_softmax(-1))).sum(-1)
    top=z.topk(16,-1)
    score=m.candidate_selector.score_candidates(candidate_ids=top.indices,unary_logits=top.values,
             hidden_states=h,predecessor_ids=torch.cat([prev[:,None],x[:,:-1]],-1))
    pos=top.indices==x[:,:,None]
    ce=-(score.log_softmax(-1)*pos).sum(-1)
    return torch.stack((((kl+ce)*credit).sum()/len(j),rank.mean(),joint.mean()))

@torch.no_grad()
def check_native(m,b,rows,index):
    args=SimpleNamespace(anchors=3,objective='kl',selector=1.,chunk=512,checkpoint_loss=False,
                         weighting='dpace',backend='sdpa',seed=0)
    rt=runtime_for(m,args).eval().requires_grad_(False)
    audit=[]
    for i in [0,1,5,7,21,76,148,191]:
        row=rows[i]
        batch,_,anchors,_,_=e.packed(m,index[row['id']],row)
        batch.update(anchors=anchors[None],anchor_keep=torch.ones_like(anchors[None],dtype=torch.bool))
        result=rt(batch,step=0,total_steps=100,collect_detailed_metrics=False)
        j=torch.arange(i*3,i*3+3,device='cuda')
        expected=float(result.numerator/result.denominator)
        observed=float(losses(m,b,b['w'],j)[0])
        audit.append([i,expected,observed,observed-expected])
    print('loss parity',audit,flush=True)
    assert max(abs(r[-1]) for r in audit)<.04
    return audit

def calibrate(m,b):
    w=torch.nn.Parameter(b['w'].float())
    idx=torch.arange(24,device='cuda')
    terms=losses(m,b,w,idx)
    gradients=[torch.autograd.grad(z,w,retain_graph=True)[0] for z in terms]
    g=torch.stack([t.flatten() for t in gradients])
    scale=g.norm(dim=-1)
    g=g/scale[:,None]
    return dict(values=terms.tolist(),norms=scale.tolist(),cosine=(g@g.T).tolist(),
                scale=(scale[0]/scale).tolist())

def run(m,b,rows,index,n,arm,lr,epochs,calibration,parity,seed):
    tag=f'adam2-{arm}-{n}-lr{lr:g}-ep{epochs}-s{seed}'
    result=e.OUT/tag
    result.mkdir(exist_ok=False)
    w=torch.nn.Parameter(b['w'].float())
    opt=torch.optim.AdamW([w],lr=lr,weight_decay=0,fused=True)
    torch.cuda.reset_peak_memory_stats()
    batch=24
    orders=torch.Generator().manual_seed(seed)
    s0,s1,s2=calibration['scale']
    ratios={'kl':[1,0,0],'rank':[1,s1,0],'joint':[1,.5*s1,.5*s2],
            'direct':[0,.5*s1,.5*s2]}[arm]
    coeff=torch.tensor(ratios,device='cuda',dtype=torch.float32)
    ref=load_file(e.OUT/'initial.safetensors',device='cuda')
    trace=[]
    elapsed=0
    for epoch in range(1,epochs+1):
        clock=time.monotonic()
        stats=[]
        order=torch.randperm(n//3,generator=orders).cuda()
        for group in order.split(batch//3):
            j=(3*group[:,None]+torch.arange(3,device='cuda')).flatten()
            opt.zero_grad(set_to_none=True)
            terms=losses(m,b,w,j)
            obj=terms.dot(coeff)
            obj.backward()
            norm=torch.nn.utils.clip_grad_norm_([w],1.,error_if_nonfinite=True)
            opt.step()
            stats.append(torch.cat([terms.detach(),norm.reshape(1)]))
        torch.cuda.synchronize()
        elapsed+=time.monotonic()-clock
        rec=dict(epoch=epoch,secs=elapsed,mean=torch.stack(stats).mean(0).tolist(),seen=epoch*n)
        if epoch in (1,3,6,12,24,epochs):
            with torch.no_grad():
                vals=sv.rerun(m,b,w.bfloat16())
                rec.update(transfer=sv.transfer(vals,ref,n),groups=e.summary(vals,n),
                           relative_w=float((w-b['w']).norm()/b['w'].float().norm()))
                e.save(result/'recent.safetensors',dict(w=w))
                print(tag,epoch,[rec['transfer'][k]['all']['final'] for k in ('fit','dev')],
                      round(rec['relative_w'],4),round(elapsed,2),flush=True)
        trace.append(rec)
        e.atomic_json(result/'progress.json',trace)
    with torch.no_grad():
        meta=dict(script=e.sha(Path(__file__)),method=arm,lr=lr,epochs=epochs,seed=seed,
            budget=batch,scales=ratios,calibration=calibration,loss_audit=parity,seconds=elapsed,
            peak=torch.cuda.max_memory_allocated())
        sv.commit(tag,b,m,n,w,dict(relative_w=rec['relative_w']),meta,rows,index)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--rates',nargs='+',type=float,default=[1.e-5,1.e-4])
    p.add_argument('--arms',nargs='+',default=['kl','rank','joint','direct'])
    p.add_argument('--epochs',type=int,default=12)
    p.add_argument('--n',type=int,default=576,choices=[36,144,576])
    p.add_argument('--seed',type=int,default=719)
    a=p.parse_args()
    b,m=sv.checked()
    rows,index=e.bank()
    b['teacher7']=get_teachers(rows,index,b)
    audit=check_native(m,b,rows,index)
    cal=calibrate(m,b)
    print('calibration',cal,flush=True)
    for lr in a.rates:
        for arm in a.arms:run(m,b,rows,index,a.n,arm,lr,a.epochs,cal,audit,a.seed)
if __name__=='__main__':main()
