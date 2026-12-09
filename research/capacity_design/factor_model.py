"""SpecForge forward KL with a separately measured first-slot ranking gradient."""
from pathlib import Path
from types import SimpleNamespace
import contextlib, math, json
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from train import materialize,runtime_for
from specforge.algorithms.objectives.inputs import prepare_blocks
import experiment as e
from factor_data import Bank,digest

class ExtraFFN(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate=nn.Linear(2048,3072,bias=False,dtype=torch.bfloat16,device='cuda')
        self.up=nn.Linear(2048,3072,bias=False,dtype=torch.bfloat16,device='cuda')
        self.down=nn.Linear(3072,2048,bias=False,dtype=torch.bfloat16,device='cuda')
        nn.init.normal_(self.gate.weight,std=.02)
        nn.init.normal_(self.up.weight,std=.02)
        nn.init.zeros_(self.down.weight)
    def forward(self,x):
        return self.down(F.silu(self.gate(x))*self.up(x))

def extended(module,args,output):
    return output+module.extra_units(args[0]) if hasattr(module,'extra_units') else output

def install(m,wide,seed):
    torch.manual_seed(seed)
    for layer in m.backbone.layers:
        assert layer.mlp.down_proj.weight.shape==(2048,6144)
        if wide:layer.mlp.add_module('extra_units',ExtraFFN())
        layer.mlp.register_forward_hook(extended)

def model():
    m=materialize(e.BASE,e.BIND,'sdpa','cuda')
    assert not m.lm_head.weight.requires_grad and not m.embed_tokens.weight.requires_grad
    return m

def runtime(m,seed,anchors=24,chunk=16):
    a=SimpleNamespace(anchors=anchors,objective='kl',selector=1.,chunk=chunk,checkpoint_loss=False,
                      weighting='dpace',backend='sdpa',seed=seed)
    return runtime_for(m,a)

def loss(rt,data,step,total,audit=False):
    batch,focus,conf=data
    m=rt.draft_model
    tap=[]
    def record(_,args,out):tap.append(out.hidden_states)
    h=m.register_forward_hook(record)
    try:r=rt(batch,step=step,total_steps=total,collect_detailed_metrics=False)
    finally:h.remove()
    assert len(tap)==1 and not r.terms
    idx=batch['anchors']
    keep=batch['anchor_keep']
    first=tap[0].reshape(*idx.shape,8,2048)[:,:,1]
    y=batch['input_ids'].gather(1,idx+1)
    if audit:
        with torch.no_grad():
            b=prepare_blocks(m.config.draft,batch)
            assert torch.equal(y[keep],b.labels[:,:,1][keep]) and torch.equal(b.weights[:,:,1].bool(),keep)
            hidden=batch[e.HEAD_KEY][torch.arange(len(idx),device=idx.device)[:,None],idx][keep]
            t=m.lm_head(hidden).float()
            assert torch.equal(t.argmax(-1),y[keep]),'teacher first logits/labels differ'
            assert (t.softmax(-1).amax(-1)-conf[keep]).abs().max()<2.e-5
            assert math.isclose(float(r.denominator),len(idx),rel_tol=2e-6,abs_tol=1e-6) and int(r.ratios['accepted_draft_tokens'][1])==int(keep.sum())
            assert not (focus&~keep).any()
    z=m.compute_logits(first[focus]) if focus.any() else None
    if z is None:rank=first.sum().float()*0.
    else:
        target=y[focus].unsqueeze(-1)
        neg=z.detach().scatter(1,target,-torch.inf).topk(16,-1).indices[:,[0,15]]
        gap=z.gather(1,neg)-z.gather(1,target)
        scale=keep.sum(1).float().reciprocal()[:,None].expand_as(keep)[focus]
        rank=((.5+gap).relu().mean(-1)*scale).sum()
    return r.numerator,rank,r.denominator,r.ratios['accepted_draft_tokens']

@torch.no_grad()
def signature(m,b):
    block=prepare_blocks(m.config.draft,b)
    h=e.forward(m,b,block)
    prev=block.input_ids.reshape(-1,8)[:,0]
    z=m.compute_logits(h[:,1:])
    v,i=z.topk(16,-1)
    chosen=m.candidate_selector.greedy_path(candidate_ids=i,unary_logits=v,hidden_states=h[:,1:],anchor_token_ids=prev)
    return {k:__import__('hashlib').sha256(x.detach().contiguous().cpu().view(torch.uint8).numpy()).hexdigest()
                for k,x in {'hidden':h,'logits':z,'top16':i,'chosen':chosen}.items()}

def calibrate(bank,seed,chunk):
    torch.manual_seed(seed)
    m=model()
    batch=bank.cal_batch()
    sig=signature(m,batch[0])
    install(m,False,seed)
    assert sig==signature(m,batch[0])
    rt=runtime(m,seed,chunk=chunk)
    base,rank,den,_=loss(rt,batch,0,64,True)
    params=[p for p in m.backbone.parameters() if p.requires_grad]
    g1=torch.autograd.grad(base/den,params,retain_graph=True,allow_unused=True)
    g2=torch.autograd.grad(rank/den,params,allow_unused=True)
    def ip(a,b):return sum((u.float()*v.float()).sum() for u,v in zip(a,b) if u is not None and v is not None)
    n1=ip(g1,g1).sqrt()
    n2=ip(g2,g2).sqrt()
    assert torch.isfinite(n1+n2) and min(float(n1),float(n2))>0
    a=dict(script=e.sha(Path(__file__)),bank=e.sha(bank.path/'stage.json'),seed=seed,anchors=int(batch[0]['anchor_keep'].sum()),
           focus=int(batch[1].sum()),ids=bank.calibration,base=float((base/den).detach()),ranking=float((rank/den).detach()),
           base_norm=float(n1),rank_norm=float(n2),ratio=float(n1/n2),cosine=float(ip(g1,g2)/n1/n2),signature=sig)
    del rt,m,params,g1,g2,base,rank
    torch.cuda.empty_cache()
    w=model()
    install(w,True,seed)
    assert signature(w,batch[0])==sig,'widened step zero differs'
    rt=runtime(w,seed,chunk=chunk)
    loss0,rank0,den0,_=loss(rt,batch,0,64,True)
    assert float((loss0/den0).detach())==a['base'] and float((rank0/den0).detach())==a['ranking']
    (loss0+rank0*a['ratio']).backward()
    grad=[float(layer.mlp.extra_units.down.weight.grad.float().norm()) for layer in w.backbone.layers]
    assert all(math.isfinite(q) and q>0 for q in grad)
    assert all(layer.mlp.extra_units.up.weight.grad.abs().max()==0 for layer in w.backbone.layers)
    return dict(a,gradient_added_down=grad,trainable_wide=sum(p.numel() for p in w.parameters() if p.requires_grad))

if __name__=='__main__':
    import sys
    bank=Bank(e.D/sys.argv[1])
    assert e.sha(e.BIND)==e.BIND_SHA and e.sha(e.BASE/'model.safetensors')==e.bench.locked_draft('incoai')[1]
    result=calibrate(bank,719,16)
    e.atomic_json(bank.path/'calibration.json',result)
    print(json.dumps(result),flush=True)
