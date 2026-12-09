"""Teach the intact five-layer draft a training-only, denoised first-slot correction."""
from pathlib import Path
import argparse
import gc
import math
from unittest.mock import patch
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from specforge.algorithms.objectives.inputs import prepare_blocks
import experiment as e
import factor_model as fm
import factor_data as fd
import windows
from history_walk import corrected
from long_schedule import evaluate


@torch.no_grad()
def guidance(ref,b,coef,alpha,check):
    visible={k:v for k,v in b.items() if k!=e.HEAD_KEY}
    block=prepare_blocks(ref.config.draft,visible)
    a=block.anchors
    assert torch.equal(a,b['anchors']) and torch.equal(block.keep,b['anchor_keep'])
    idx=torch.arange(len(a),device=a.device)[:,None]
    raw=visible['hidden_states'][idx,(a-1).clamp_min(0),-2048:].reshape(-1,2048)
    h=e.forward(ref,visible,block)
    y=corrected(h,raw,coef,alpha)[:,1].reshape(*a.shape,2048)
    if check:
        assert not h.requires_grad and not y.requires_grad
        assert torch.equal(block.labels[:,:,1][block.keep],visible['input_ids'][idx,a+1][block.keep])
        assert torch.equal(ref.lm_head(b[e.HEAD_KEY][idx,a][block.keep]).argmax(-1),block.labels[:,:,1][block.keep])
        # A single anchor per row makes a direct, unambiguous causality test.
        j=a[:,:1]
        first=prepare_blocks(ref.config.draft,dict(visible,anchors=j,anchor_keep=j>0))
        frozen=e.forward(ref,visible,first)
        z=visible['hidden_states']
        mask=torch.arange(z.shape[1],device=z.device)[None]>=j
        permuted=torch.where(mask[...,None],-z,z)
        assert torch.equal(frozen,e.forward(ref,dict(visible,hidden_states=permuted),first))
        assert torch.equal(raw.reshape(*a.shape,2048)[:,0],permuted[idx[:,0],j[:,0]-1,-2048:])
    return y,h[:,1].reshape_as(y)


def observe(rt,b,step,total,fn,ref,coef,alpha,zh,check=False):
    saved=[]
    handle=rt.draft_model.register_forward_hook(lambda mod,args,out:saved.append(out.hidden_states))
    try:num,den,rate,stats=fn(rt,b,step,total)
    finally:handle.remove()
    assert len(saved)==1
    keep=b['anchor_keep']
    h=saved[0].reshape(*keep.shape,8,2048)[:,:,1]
    if not any(zh):
        return num,h.flatten()[0]*0,den,rate,stats,0
    target,base=guidance(ref,b,coef,alpha,check)
    if check:assert torch.equal(h[keep].detach(),base[keep])
    selected=keep&torch.tensor(zh,device=h.device)[:,None]
    # One supervised average per Chinese response. Do not renormalize the
    # remaining languages, and do not change any of the original loss weights.
    unit=F.normalize(h[selected].float(),dim=-1)
    goal=F.normalize(target[selected].float(),dim=-1)
    error=.5*(unit-goal).square().sum(-1)
    weight=keep.sum(1).float().reciprocal()[:,None].expand_as(keep)[selected]
    return num,(weight*error).sum(),den,rate,stats,len(error)


def calibrate(bank,p,ref,coef,alpha):
    torch.manual_seed(p['seed'])
    m=fm.model()
    rt=windows.runtime(m,p['width'],p['batch'],p['terms']['B'])
    visits=[]
    for i in bank.calibration:
        d=bank.rows[i]
        first=d['prompt_tokens']
        assert d['response']=='zh'
        visits.append(dict(id=i,anchors=list(range(first,first+min(d['assistant_tokens']-1,p['width'])))))
    b=windows.pack(bank,visits)
    num,extra,den,rate,_,n=observe(rt,b,0,p['steps'],windows.step,ref,coef,alpha,[True]*len(visits),True)
    assert math.isclose(rate,p['cal']['rate'],rel_tol=1e-5)
    params=[q for q in m.backbone.parameters() if q.requires_grad]
    grads=[torch.autograd.grad(v/den,params,retain_graph=True,allow_unused=True) for v in [num,extra]]
    def dot(x,y):return sum((a.float()*c.float()).sum() for a,c in zip(x,y,strict=True)
                              if a is not None and c is not None)
    u,v=grads
    a,b=dot(u,u).sqrt(),dot(v,v).sqrt()
    assert torch.isfinite(a+b) and min(float(a),float(b))>0
    return dict(anchors=n,base=float(num.detach()/den),extra=float(extra.detach()/den),
                norm=float(a),extra_norm=float(b),cosine=float(dot(u,v)/a/b),ratio=float(a/b),
                calibrated_on=bank.calibration,teacher_projection=True,causal=True,initial_equal=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--tag',required=True)
    p.add_argument('--check',action='store_true')
    p.add_argument('--strength',type=float,default=.25)
    a=p.parse_args()
    home=e.D/'history-coeff01'
    old=e.D/'factor/coverage6400-03'
    base=e.read(old/'protocol.json')
    plan=e.read(old/'schedule.json')
    assert fd.digest(plan)==base['schedule']['sha256']
    folder=e.D/'factor'/a.tag
    assert not folder.exists()
    for k,s in base['code'].items():assert e.sha(Path(__file__).with_name(k))==s,k
    bank=fd.Bank(e.D/base['bank'])
    assert bank.meta==base['bank_receipt']
    fit=e.read(home/'fit.json')
    receipt=e.D/'history-bank01/receipt.json'
    assert fit['receipt']==e.sha(receipt) and fit['params']==e.sha(home/'linear.safetensors')
    assert fit['writer']==e.sha(Path(__file__).with_name('history_coefficients.py')) and fit['max_error']==0
    proof=e.read(receipt)
    assert proof['bank']==bank.meta and fit['alpha']==.25
    assert {v['id'] for v in proof['index'] if v['part']!=2}<=set(bank.train)
    assert all(v['id'] in bank.train for batch in plan for v in batch)
    assert len(plan)==6400 and base['checkpoints']==[1600,3200,4800,6400]
    ref=e.model_base()
    coef=load_file(home/'linear.safetensors',device='cuda')
    cal=calibrate(bank,base,ref,coef,fit['alpha'])
    gc.collect()
    torch.cuda.empty_cache()
    print('calibration',cal,flush=True)
    if a.check:return
    spec=dict(base,tag=a.tag,parent=fd.digest(base),paired_tag=base['tag'],history=cal,
              guidance_source=e.sha(home/'fit.json'),strength=a.strength,code=dict(base['code']))
    for k in ('distill_history.py','history_walk.py','history_fit.py','history_coefficients.py'):
        spec['code'][k]=e.sha(Path(__file__).with_name(k))
    folder.mkdir(exist_ok=False)
    e.atomic_json(folder/'protocol.json',spec)
    e.atomic_json(folder/'schedule.json',plan)
    step=windows.step
    counts=[]
    def train(rt,b,i,total):
        visits=plan[i]
        assert b['anchors'].tolist()==[v['anchors'] for v in visits]
        zh=[bank.rows[v['id']]['response']=='zh' for v in visits]
        num,extra,den,rate,stats,n=observe(rt,b,i,total,step,ref,coef,fit['alpha'],zh,i==0)
        assert n==sum(len(v['anchors']) for v,ok in zip(visits,zh,strict=True) if ok)
        loss=num+cal['ratio']*a.strength*extra
        assert torch.isfinite(loss)
        counts.append(n)
        if (i+1)%200==0 or not i:
            print('guidance',i+1,round(float(num.detach()/den),6),round(float(extra.detach()/den),7),
                  'zh',sum(counts),flush=True)
        return loss,den,rate,stats
    with patch.object(windows,'step',train):
        windows.run(bank,folder,'B',spec['terms']['B'],plan,spec)
    e.atomic_json(folder/'guidance.json',dict(protocol=fd.digest(spec),counts=counts,total=sum(counts)))
    del ref,coef
    gc.collect()
    torch.cuda.empty_cache()
    evaluate(folder,spec,bank)
    print('complete',a.tag,flush=True)


if __name__=='__main__':main()
