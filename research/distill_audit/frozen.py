"""Paired, inference-only draft diagnostics on archived training and diagnostic features."""
from pathlib import Path
from collections import defaultdict
import hashlib, json, os, sys, time
import numpy as np
import torch
from common import atomic_json, read_rows, LOCK
from convert import draft_config, from_serving, sha
from train import materialize
from train_data import index_records, cpu_batch, to_device, HEAD_KEY
from specforge.algorithms.objectives.inputs import prepare_blocks
from specforge.losses.position_weights import dpace_weights
import bench

OUT=Path('work/distill-audit-v1/results')
CROSS=Path('work/cross-language-v1/main01')
S=Path('work/scale')
BASE=Path('models/incoai')
BIND=Path('work/bindings.safetensors')
ARMS={'ce':'runs','kl':'kl','dual':'dual','sharp':'sharp'}
def load(p):return json.loads(p.read_text())
def arm(k):
    if k=='init':return BASE
    if k=='mix':return Path('work/blends/CE-Early100/serving')
    return S/ARMS[k]/'C/step-000500/serving'

def locked(k):
    path=arm(k)
    if k=='init': expected=bench.locked_draft('incoai')[1]
    else:
        trip=load(path.parent/'roundtrip.json')
        assert trip['bitwise_equal']
        expected=trip['export_sha256']
    assert sha(path/'model.safetensors')==expected
    return expected

def specs(mode):
    if mode=='cross':
        recipe=load(CROSS/'recipe.json')
        log=load(CROSS/'summary.json')
        assert recipe['fields']['split']=='diagnostic' and recipe['sha256']==log['recipe']
        for k in ['qa','features']:
            assert sha(CROSS/(k+'.jsonl'))==log['sha256'][k]
        for rec,q in zip(index_records(CROSS/'features.jsonl',draft_config()),read_rows(CROSS/'qa.jsonl'),strict=True):
            assert rec.id==q['id'] and q['kept']==rec.supervised and rec.ids_hash==q['input_sha256']
            if rec.scenario=='copy': continue
            steps=[t for t in q['steps'] if t['offset']+1<q['kept']]
            if not steps:continue
            off=[t['offset'] for t in steps]
            yield rec,'live',off,[t['scores'][0]['target'] for t in steps]
        return
    plan=load(OUT/'plan.json')
    assert plan['train']==sha(S/'indices/C.jsonl')
    assert plan['schedule']==sha(S/'kl/C/schedule.json')
    funcs={'soft':['AB','val'],'credit':['C']}
    for name in funcs[mode]:
        index=S/'indices'/(name+'.jsonl')
        assert sha(index)==plan['index'][name]
        for rec in index_records(index,draft_config(),soft=True,bindings_sha256=bindings):
            for row in plan[mode].get(rec.id,[]):
                assert rec.ids_hash==row['hash']
                yield rec,row['group'],row['off'],None

def project(m,batch,rec,off,yref,mode):
    anchors=torch.tensor(off,device='cuda')+rec.length-rec.supervised
    assert 0<=min(off) and max(off)+1<rec.supervised
    local=dict(batch,anchors=anchors[None],anchor_keep=torch.ones_like(anchors[None],dtype=torch.bool))
    block=prepare_blocks(m.config.draft,local)
    out=m(block.input_ids,batch['hidden_states'],block.layer_inputs,output_logits=False)
    n=7 if mode=='credit' else 1
    h=out.hidden_states.reshape(len(off),8,-1)[:,1:n+1].contiguous()
    label=block.labels[0,:,1:n+1]
    mask=block.weights[0,:,1:n+1].bool()
    ind=anchors[:,None]+torch.arange(n,device='cuda')
    if yref is not None:assert label.flatten().tolist()==yref
    assert torch.equal(label[mask],batch['input_ids'][0,(ind+1)[mask]])
    scores=m.compute_logits(h).flatten(0,1)
    top=scores.topk(16,dim=-1)
    prev=batch['input_ids'][0,ind.clamp_max(rec.length-1)].flatten()
    sel=m.candidate_selector.score_candidates(candidate_ids=top.indices,unary_logits=top.values,
             hidden_states=h.flatten(0,1),predecessor_ids=prev).float()
    label=label.flatten().clamp_min(0)
    logq=scores.float().log_softmax(-1)
    def gather(x,y):return x.gather(1,y[:,None]).flatten()
    def inside(y):return (top.indices==y[:,None]).any(-1)
    lny=gather(logq,label)
    ret=dict(offset=(anchors-rec.length+rec.supervised).repeat_interleave(n),slot=torch.arange(1,n+1,device='cuda').repeat(len(off)),
             sampled=label,nll=-lny,gate=inside(label))
    if mode=='cross': target=label
    else:
        hidden=batch[HEAD_KEY][0,ind.clamp_max(rec.length-2)].flatten(0,1)
        teacher=m.lm_head(hidden).float()
        logp=teacher.log_softmax(-1)
        p=logp.exp()
        target=teacher.argmax(-1)
        ret.update(pmax=gather(p,target),kl=(p*(logp-logq)).sum(-1),
                   overlap=torch.minimum(p,logq.exp()).sum(-1),entropy=-(p*logp).sum(-1),
                   teacher_sample=gather(p,label))
        if mode=='credit':
            w=dpace_weights(lny.exp().view_as(mask),mask,alpha=.5)*mask
            ret.update(credit=w.flatten(),credit_equal=torch.ones_like(lny),hard_p=lny.exp())
            assert torch.isfinite(w).all()
    gold=gather(scores,target)
    covered=inside(target)
    raw=top.indices[:,0]
    pick=gather(top.indices,sel.argmax(-1))
    winner=torch.where(raw==target,top.values[:,1],top.values[:,0])
    ret.update(target=target,logp=gather(logq,target),covered=covered,raw=raw==target,hit=pick==target,
               margin=gold.float()-winner.float(),cut=gold.float()-top.values[:,15].float(),
               rank=(scores>gold[:,None]).sum(-1)+1)
    return list(ret),torch.stack([x.float() for x in ret.values()],1)[mask.flatten()].cpu().numpy()

def normdiff(init,model):
    result={}
    for name in ['backbone','selector']:
        sums=torch.zeros(4,device='cuda',dtype=torch.float64)
        for key,t in model.state_dict().items():
            if ('candidate_selector' in key)!=(name=='selector'):continue
            a=init[key].to(t.device).float()
            sums+=torch.stack([(a-t.float()).square().sum(),a.square().sum(),(t!=a).sum(),a.new_tensor(a.numel())]).double()
        d,b,c,n=sums.tolist()
        result[name]=dict(n=n,relative=(d/b)**.5 if b else None,changed=c/n if n else None)
    return result

@torch.inference_mode()
def run(mode,arms):
    global bindings
    bindings=sha(BIND)
    assert bindings=='86105f5ae1d542232444f42e3f45e75a705643c535207522b62461dca759a2db'
    basehash=locked('init')
    model=materialize(BASE,BIND,'sdpa','cuda').eval().requires_grad_(False)
    initial=from_serving(BASE,backend='sdpa').state_dict()
    rows=list(specs(mode))
    print('bank',mode,len(rows),flush=True)
    assert rows
    for tag in arms:
        start=time.monotonic()
        digest=locked(tag)
        if tag!='init':model.load_state_dict(from_serving(arm(tag),backend='sdpa').state_dict(),strict=True)
        else:model.load_state_dict(initial,strict=True)
        assert not model.training and not torch.is_grad_enabled() and not any(t.requires_grad for t in model.parameters())
        diff=normdiff(initial,model)
        table=[]
        desc=[]
        for i,(rec,group,off,y) in enumerate(rows):
            batch=to_device(cpu_batch([rec]),'cuda')
            chunk=16 if mode=='credit' else 48
            ns=0
            for j in range(0,len(off),chunk):
                keys,values=project(model,batch,rec,off[j:j+chunk],None if y is None else y[j:j+chunk],mode)
                assert np.isfinite(values).all()
                ns+=len(values)
                table.append(values)
            desc.append([rec.id,rec.lang,group,ns])
            if i%250==0:print(tag,i,round(time.monotonic()-start,2),flush=True)
        p=OUT/(mode+'-'+tag)
        matrix=np.concatenate(table)
        with p.with_suffix('.tmp').open('wb') as f:np.savez_compressed(f,values=matrix)
        os.replace(p.with_suffix('.tmp'),p.with_suffix('.npz'))
        atomic_json(p.with_suffix('.json'),dict(keys=keys,records=desc,mode=mode,arm=tag,sha256=digest,
            data_sha256=sha(p.with_suffix('.npz')),bindings=bindings,init=basehash,script=sha(Path(__file__)),
            recipe=load(CROSS/'recipe.json')['sha256'] if mode=='cross' else sha(OUT/'plan.json'),
            weights=diff,seconds=time.monotonic()-start))
        print('done',mode,tag,matrix.shape,round(time.monotonic()-start,2),flush=True)

if __name__=='__main__':run(sys.argv[1],sys.argv[2:])
