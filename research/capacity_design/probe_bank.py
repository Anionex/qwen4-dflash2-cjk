"""Build a source-isolated bank of frozen, legal proposal features."""
import base64, hashlib, json, random, re, time
from pathlib import Path
from collections import Counter
import torch
import experiment as e
from specforge.algorithms.objectives.inputs import prepare_blocks

V=248320
DIR=e.D/'probe'
HAN=re.compile('[\u3400-\u9fff]')
def lexicon():
    path=Path('models/teacher/tiktoken.model')
    assert e.sha(path)==e.LOCK['teacher']['files'][path.name]['sha256']
    lex=torch.zeros(V,dtype=torch.bool)
    for line in path.read_bytes().splitlines():
        a,b=line.split()
        lex[int(b)]=bool(HAN.search(base64.b64decode(a).decode('utf8','replace')))
    return lex

def key(x):return hashlib.sha256(('probe-v1:'+x).encode()).hexdigest()

@torch.no_grad()
def main():
    start=time.monotonic()
    DIR.mkdir(exist_ok=True)
    plan=e.read(e.DATA)
    dev={r['id'] for r in plan['micro_dev']}
    rows,index=e.bank()
    m=e.model_base()
    src={r['id']:r['source'] for r in map(json.loads,open(e.INDEX.parent/'replay.jsonl'))}
    pool=[r for r in index.values() if r.lang=='zh' and src[r.id]!='synthetic/train']
    assert len(pool)==600
    holdout={r.id for r in pool if src[r.id]!='twllm'}
    # Disjoint answers. The in-source split includes every pre-assigned twllm holdout.
    same={r.id for r in pool if r.id in dev and r.id not in holdout}
    assert not holdout&same and (dev <= holdout|same)
    lex=lexicon()
    seen={}
    def hook(k):
        def keep(_,a,x):seen[k]=x.detach()
        return keep
    hooks=[m.fusion.register_forward_hook(hook('fused')),m.backbone.layers[0].register_forward_hook(hook('early'))]
    entries=[]
    chunks=[]
    for i,r in enumerate(sorted(pool,key=lambda x:key(x.id))):
        group='source' if r.id in holdout else 'same' if r.id in same else 'fit'
        batch=e.to_device(e.cpu_batch([r]),'cuda')
        ids=batch['input_ids'][0].cpu().tolist()
        cut=r.length-r.supervised
        earliest={}
        for pos,x in enumerate(ids):earliest.setdefault(x,pos)
        offs=sorted(random.Random(key(r.id)).sample(range(r.supervised-1),min(96,r.supervised-1)))
        j=torch.tensor(offs,device='cuda')+cut
        local=dict(batch,anchors=j[None],anchor_keep=torch.ones_like(j[None],dtype=torch.bool))
        blk=prepare_blocks(m.config.draft,local)
        h=e.forward(m,batch,blk)[:,1]
        assert torch.equal(blk.labels[0,:,1],batch['input_ids'][0,j+1])
        fused=seen['fused'][0,j-1]
        early=seen['early'].view(-1,8,2048)[:,1]
        terminal=batch[e.HEAD_KEY][0,j]
        raw=m.lm_head(terminal).float()
        t=raw.argmax(-1)
        pmax=raw.softmax(-1).amax(-1)
        new=torch.tensor([earliest.get(ti,10**9)>a for a,ti in zip(j.tolist(),t.tolist(),strict=True)])
        flags=dict(new=new,han=lex[t.cpu()],pmax=pmax,truth=t,sampled=blk.labels[0,:,1],prev=batch['input_ids'][0,j],
                   off=j-cut,answer=torch.full_like(t,i),group=torch.full_like(t,('fit','same','source').index(group)))
        vs=dict(late=h,fused=fused,early=early,teacher=terminal,**flags)
        assert all(x.shape[0]==len(j) for x in vs.values())
        chunks.append({k:v.contiguous().cpu() for k,v in vs.items()})
        entries.append(dict(id=r.id,source=src[r.id],group=group,positions=len(j),tokens_hash=r.ids_hash))
        if (i+1)%100==0:print('probe data',i+1,round(time.monotonic()-start,2),flush=True)
    for handle in hooks:handle.remove()
    b=e.join(chunks)
    b['focus']=b['han'] & b['new'] & (b['pmax']>=.9)
    assert len(b['truth'])==sum(x['positions'] for x in entries)
    assert not dev & {x['id'] for x in entries if x['group']=='fit'}
    dst=DIR/'readouts.safetensors'
    e.save(dst,b)
    counts={k:dict(answers=sum(x['group']==k for x in entries),all=int((b['group']==i).sum()),
           novel=int(((b['group']==i)&b['new']&b['han']).sum()),focus=int(((b['group']==i)&b['focus']).sum()))
           for i,k in enumerate(('fit','same','source'))}
    e.atomic_json(DIR/'readouts.json',dict(writer=e.sha(Path(__file__)),archive=e.sha(dst),
        teacher=e.LOCK['teacher']['revision'],index=e.INDEX_SHA,split=e.PLAN_SHA,bindings=e.BIND_SHA,
        model=e.bench.locked_draft('incoai')[1],rows=entries,counts=counts))
    print('done',counts,round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':main()
