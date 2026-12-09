"""Scan deployable scalar edits of a DFlash2 transition codebook on fixed validation data."""
import argparse
from pathlib import Path
import time
import torch
from specforge.algorithms.objectives.inputs import prepare_blocks
import experiment as e
from factor_data import Bank,digest
from factor_eval import restore
from probe_bank import lexicon


def definitions():
    return [('all',1.)]+[(gate,gain) for gate in ('all','previous_han','candidate_han')
         for gain in (.5,.75,.875,1.125,1.25,1.5)]


def edits(selector,h,prev,top,han):
    """Fold each scale into the stored BF16 factor before the native dot product."""
    u,ids=top
    vec=selector.hidden_projection(h)
    before=selector.predecessor_codebook[prev]
    after=selector.successor_codebook[ids]
    scores=[]
    for gate,gain in definitions():
        p,q=before,after
        if gate=='candidate_han':
            q=torch.where(han[ids][...,None],(q.float()*gain).to(q.dtype),q)
        else:
            changed=(p.float()*gain).to(p.dtype)
            p=changed if gate=='all' else torch.where(han[prev,None],changed,p)
        scores.append(u+torch.einsum('...r,...kr->...k',p*vec,q))
    return torch.stack(scores)


@torch.inference_mode()
def score(m,rec,han,base):
    b=e.to_device(e.cpu_batch([rec]),'cuda')
    pos=rec.length-rec.supervised
    out=[]
    for ax in torch.arange(pos,rec.length-1,device='cuda').split(32):
        blocks=prepare_blocks(m.config.draft,dict(b,anchors=ax[None],anchor_keep=ax[None]>=0))
        h=e.forward(m,b,blocks)[:,1:]
        labels=blocks.labels[0,:,1:].clamp_min(0)
        keep=blocks.weights[0,:,1:].bool()
        prev=torch.cat([b['input_ids'][0,ax,None],labels[:,:-1]],1)
        z=m.compute_logits(h)
        vals,ids=z.topk(16,-1)
        raw=m.candidate_selector.greedy_path(candidate_ids=ids,unary_logits=vals,
                  hidden_states=h,anchor_token_ids=prev[:,0])
        result=[]
        for j in range(7):
            grid=edits(m.candidate_selector,h[:,j],prev[:,j],(vals[:,j],ids[:,j]),han)
            picked=ids[:,j][None].expand(len(grid),-1,-1).gather(2,grid.argmax(-1,keepdim=True)).squeeze(-1)
            result.append((picked==labels[None,:,j])&keep[None,:,j])
        hits=torch.stack(result,2).int().cumprod(2)
        assert torch.equal(hits[0],((raw==labels)&keep).int().cumprod(1))
        out.append(hits.sum(-1).byte().cpu())
        del z
    data=torch.cat(out,1)
    expected=bytes.fromhex(base['masks'])[::3]
    assert list(data[0].numpy())==[sum(x&((1<<k)-1)==(1<<k)-1 for k in range(1,8)) for x in expected]
    return dict(id=rec.id,response=base['response'],lang=base['lang'],bucket=base['bucket'],
                tokens=rec.supervised,amounts=data.numpy().tobytes().hex())


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(exist_ok=False)
    root=e.D/'factor/coverage6400-03'
    spec=e.read(root/'protocol.json')
    bank=Bank(e.D/spec['bank'])
    assert bank.meta==spec['bank_receipt']
    han=lexicon().cuda()
    for mode,step in [('base',0),('B-4800',4800)]:
        start=time.monotonic()
        original=e.read(root/'evaluation'/(mode+'-dev.json'))
        assert original['sha256']==digest(original['rows']) and original['protocol']==digest(spec)
        if step:
            m,c=restore(root,'B',step,spec)
            assert c['sha256']==original['checkpoint']
        else:
            m=e.model_base()
            assert original['checkpoint']==e.bench.locked_draft('incoai')[1]
        results=[]
        for k,v in zip(bank.dev,original['rows'],strict=True):
            assert k==v['id']
            results.append(score(m,bank.records[k],han,v))
            if len(results)%20==0:print(mode,len(results),round(time.monotonic()-start,1),flush=True)
        record=dict(rows=results,sha256=digest(results),reference=original['sha256'],model=original['checkpoint'],
                    variants=definitions(),writer=e.sha(Path(__file__)),subset='validation',verified_prefixes=True)
        e.atomic_json(a.out/(mode+'.json'),record)
        del m
    print('complete',flush=True)


if __name__=='__main__':
    main()
