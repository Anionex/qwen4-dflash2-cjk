"""Extract an auditable, causal last-layer replay and run real BF16 comparisons."""
import json
import os
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from common import atomic_json, LOCK
from convert import draft_config, sha
from train import materialize, alignment_probe
from train_data import index_records, cpu_batch, to_device, HEAD_KEY
from specforge.algorithms.objectives.inputs import prepare_blocks
import bench

D = Path('work/capacity-v1')
OUT = D/'output'
DATA = D/'inputs/micro.json'
INDEX = Path('work/scale/indices/C.jsonl')
BIND = Path('work/bindings.safetensors')
BASE = Path('models/incoai')
KINDS = ('outside','inside_miss','correct')
PLAN_SHA = 'd1e9e4866c226fbd4d99adaafb8d6e8e8b4b566f009011e6374a8302bcd060fe'
BIND_SHA = '86105f5ae1d542232444f42e3f45e75a705643c535207522b62461dca759a2db'
INDEX_SHA = '0ed7db760423973439c892dfc149b95b1e47bc64e1297119a2a17115473fe6c1'

def read(p):return json.loads(p.read_text())

def save(p,tensors):
    tmp=p.with_suffix('.part')
    save_file({k:v.detach().contiguous().cpu().clone() for k,v in tensors.items()},tmp)
    os.replace(tmp,p)

def model_base():
    assert sha(BIND)==BIND_SHA and sha(BASE/'model.safetensors')==bench.locked_draft('incoai')[1]
    m=materialize(BASE,BIND,'sdpa','cuda').eval().requires_grad_(False)
    assert m.unary_logits_transform_is_identity() and len(m.backbone.layers)==5
    assert m.backbone.layers[-1].mlp.down_proj.weight.shape==(2048,6144)
    assert m.backbone.final_norm.config.weight_offset==0
    return m

def bank():
    assert sha(DATA)==PLAN_SHA and sha(INDEX)==INDEX_SHA
    raw=read(DATA)
    rows=raw['micro_fit']+raw['micro_dev']
    assert len(set(t['id'] for t in rows))==len(rows)==288 and len(raw['micro_fit'])==192
    index={r.id:r for r in index_records(INDEX,draft_config(),soft=True,bindings_sha256=BIND_SHA)}
    return rows,index

def packed(m,rec,entry):
    assert rec.ids_hash==entry['data_hash'] and rec.id==entry['id'] and rec.lang=='zh'
    batch=to_device(cpu_batch([rec]),'cuda')
    anchors=torch.tensor([entry['anchors'][k]['offset'] for k in KINDS],device='cuda')+rec.length-rec.supervised
    target=torch.tensor([entry['anchors'][k]['target'] for k in KINDS],device='cuda')
    blocks=prepare_blocks(m.config.draft,dict(batch,anchors=anchors[None],
                            anchor_keep=torch.ones_like(anchors[None],dtype=torch.bool)))
    assert torch.equal(blocks.labels[0,:,1],target)
    assert torch.equal(batch['input_ids'][0,anchors+1],target)
    assert torch.equal(blocks.input_ids.reshape(-1,8)[:,0],batch['input_ids'][0,anchors])
    teacher=batch[HEAD_KEY][0,anchors]
    return batch,blocks,anchors,teacher,target

def forward(m,batch,block):
    return m(block.input_ids,batch['hidden_states'],block.layer_inputs,output_logits=False).hidden_states.reshape(-1,8,2048)

def scoring(m,h,prev,t,teacher=None):
    """The native seven-proposal projection is the decision reference."""
    logits=m.compute_logits(h[:,1:])
    top=logits.topk(16,-1)
    path=m.candidate_selector.greedy_path(candidate_ids=top.indices,unary_logits=top.values,
                                        hidden_states=h[:,1:],anchor_token_ids=prev)
    z=logits[:,0].float()
    vals=top.values[:,0].float()
    ids=top.indices[:,0]
    sel=m.candidate_selector.score_candidates(candidate_ids=ids,unary_logits=top.values[:,0],
            hidden_states=h[:,1],predecessor_ids=prev).float()
    y=z.gather(1,t[:,None]).flatten()
    covered=(ids==t[:,None]).any(-1)
    truth=sel.masked_fill(ids!=t[:,None],-torch.inf).amax(-1)
    other=sel.masked_fill(ids==t[:,None],-torch.inf).amax(-1)
    metrics=dict(rank=(z>y[:,None]).sum(-1)+1,covered=covered,hit=path[:,0]==t,raw=ids[:,0]==t,
                 margin=y-torch.where(ids[:,0]==t,vals[:,1],vals[:,0]),cut=y-vals[:,15],
                 sel_gap=torch.where(covered,truth-other,torch.zeros_like(truth)),
                 nll=-z.log_softmax(-1).gather(1,t[:,None]).flatten(),pick=path[:,0],first=ids[:,0])
    if teacher is not None:
        logp=m.lm_head(teacher).float().log_softmax(-1)
        assert torch.equal(logp.argmax(-1),t)
        p=logp.exp()
        metrics.update(kl=(p*(logp-z.log_softmax(-1))).sum(-1),confidence=p.amax(-1),
                       overlap=torch.minimum(p,z.softmax(-1)).sum(-1))
    return metrics,path

def record(m,entry,batch,blocks,anchors,teacher,t):
    h=forward(m,batch,blocks)
    prev=blocks.input_ids.reshape(-1,8)[:,0]
    values,path=scoring(m,h,prev,t,teacher)
    labels=blocks.labels[0,:,1:]
    mask=blocks.weights[0,:,1:].bool()
    values['accepted']=((path==labels)&mask).long().cumprod(1).sum(1)
    values['target']=t
    return h,values

def write_metrics(p,metrics):
    save(p,metrics)
    for k,x in metrics.items():
        if x.is_floating_point():assert torch.isfinite(x).all(),k

def join(lst):
    return {k:torch.cat([v[k] for v in lst]) for k in lst[0]}

def describe(metrics,idx):
    sub={}
    for name,col in [('all',None),*zip(KINDS,range(3))]:
        w=idx if col is None else idx[idx%3==col]
        if not len(w):continue
        x={k:t[w].double().cpu() for k,t in metrics.items()}
        z={k:float(v.mean()) for k,v in x.items() if k not in ('target','pick','first','sel_gap')}
        z.update(n=len(w),median_rank=float(x['rank'].quantile(.5)),
                 hits=int(x['hit'].sum()),entered=int(x['covered'].sum()),raw_hits=int(x['raw'].sum()))
        sub[name]=z
    return sub

def summary(metrics,n):
    return dict(fit=describe(metrics,torch.arange(n)),dev=describe(metrics,torch.arange(576,864)))

@torch.inference_mode()
def capture():
    start=time.monotonic()
    m=model_base()
    rows,index=bank()
    chk=alignment_probe(m,index[rows[0]['id']],'cuda')
    assert chk['future_max_abs_diff']==0 and chk['prefix_max_abs_diff']>0
    print('aligned',chk,flush=True)
    final=m.backbone.layers[-1]
    seen={}
    def retain(k):
        def hook(mod,args):
            seen[k]=args[0].detach().clone()
        return hook
    def output(k):
        def hook(mod,args,value):
            seen[k]=value.detach().clone()
        return hook
    handles=[final.post_attention_layernorm.register_forward_pre_hook(retain('b')),
             final.mlp.down_proj.register_forward_pre_hook(retain('u')),
             final.mlp.down_proj.register_forward_hook(output('v')),
             final.mlp_conv.kernel_projection.register_forward_hook(output('delta')),
             m.backbone.final_norm.register_forward_pre_hook(retain('r'))]
    all_tensors=[]
    metrics=[]
    for j,entry in enumerate(rows):
        seen.clear()
        batch,blocks,anchors,teacher,t=packed(m,index[entry['id']],entry)
        h,stat=record(m,entry,batch,blocks,anchors,teacher,t)
        metrics.append(stat)
        b,u,v,d,r=[seen[k].reshape(3,8,-1) for k in ('b','u','v','delta','r')]
        a=d.reshape(3,8,2,2,128)[:,:,1].reshape(1,24,2,128)
        out=final.mlp_conv.finish(v.reshape(1,24,-1),a).reshape_as(r)
        assert torch.equal(b+out,r)
        assert torch.equal(m.backbone.final_norm(r),h)
        c=final.mlp_conv.base_kernel[1][None]+a.reshape(3,8,2,128)[:,1].repeat_interleave(16,dim=-1)
        assert torch.equal(b[:,1]+(c[:,0]*v[:,1]+c[:,1]*v[:,0]),r[:,1])
        local=dict(b=b,u=u,v=v,coeff=a.reshape(3,8,2,128),c=c,r=r,h=h,
                   teacher=teacher,target=t,prev=blocks.input_ids.reshape(-1,8)[:,0],
                   labels=blocks.labels[0,:,1:],mask=blocks.weights[0,:,1:].bool(),anchors=anchors)
        all_tensors.append({k:x.detach().cpu() for k,x in local.items()})
        if j%64==0:print('captured',j,round(time.monotonic()-start,2),flush=True)
    for hook in handles:hook.remove()
    tensors=join(all_tensors)
    tensors.update(w=final.mlp.down_proj.weight.detach().cpu(),gamma=m.backbone.final_norm.weight.detach().cpu())
    dst=OUT/'bank.safetensors'
    save(dst,tensors)
    vals=join(metrics)
    write_metrics(OUT/'initial.safetensors',vals)
    assert (vals['confidence']>.89).all()
    meta=dict(script=sha(Path(__file__)),data=PLAN_SHA,bindings=BIND_SHA,teacher=LOCK['teacher']['revision'],
              weights=bench.locked_draft('incoai')[1],index=INDEX_SHA,archive=sha(dst),
              initial=sha(OUT/'initial.safetensors'),align=chk,seconds=time.monotonic()-start,
              gamma_min_abs=float(tensors['gamma'].abs().min()),groups=summary(vals,576))
    atomic_json(OUT/'capture.json',meta)
    print('done',meta['seconds'],meta['gamma_min_abs'],flush=True)

if __name__=='__main__':capture()
