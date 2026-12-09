"""Legal predecessor readouts for a training-only linear prediction experiment."""
import argparse
from pathlib import Path
import random
import time
import torch
import experiment as e
from factor_data import Bank,digest
from specforge.algorithms.objectives.inputs import prepare_blocks


@torch.no_grad()
def collect(home):
    bank=Bank(e.D/'stage2400')
    net=e.model_base()
    chosen=lambda i:bank.rows[i]['response']=='zh'
    train=sorted(filter(chosen,bank.train),key=lambda i:digest(['history-v1',i]))
    dev=sorted(filter(chosen,bank.dev))
    assert len(dev)==57 and not set(train)&set(dev)
    assert not set(bank.calibration)&set(train)
    held=set(train[:128])
    ids=train+dev
    tap={}
    def save(_,args,v):tap['fused']=v
    hook=net.fusion.register_forward_hook(save)
    outputs=[]
    index=[]
    start=time.monotonic()
    for num,i in enumerate(ids):
        r=bank.records[i]
        d=bank.rows[i]
        b=e.to_device(e.cpu_batch([r]),'cuda')
        offsets=[pos[0] for pos in d['visits']]
        if i in train:
            offsets=sorted(random.Random('history-v1/'+i).sample(offsets,min(len(offsets),48)))
        part=2 if i in dev else int(i in held)
        ax=torch.tensor(offsets,device='cuda')+d['prompt_tokens']
        index.append(dict(id=i,part=part,n=len(ax),input_hash=d['input_sha256'],offsets=offsets))
        for j in ax.split(32):
            b0={k:v for k,v in b.items() if k!=e.HEAD_KEY}
            assert int(j.min())>=d['prompt_tokens'] and int(j.max())<r.length-1
            blocks=prepare_blocks(net.config.draft,dict(b0,anchors=j[None],anchor_keep=j[None]>=0))
            late=e.forward(net,b0,blocks)[:,1]
            last=tap['fused'][0,j-1]
            # H[a-1] emitted the visible anchor, H[a] emitted the unknown proposal.
            prev=b['input_ids'][0,j]
            target=b['input_ids'][0,j+1]
            legal=b[e.HEAD_KEY][0,j-1]
            answer=b[e.HEAD_KEY][0,j]
            assert torch.equal(net.lm_head(legal).argmax(-1),prev)
            assert torch.equal(net.lm_head(answer).argmax(-1),target)
            assert torch.equal(blocks.labels[0,:,1],target)
            assert torch.equal(blocks.input_ids.reshape(-1,8)[:,0],prev)
            assert legal.shape==answer.shape==late.shape==last.shape
            if num in (0,len(train),len(ids)-1):
                # The same legal history must predict an identical first slot
                # after all not-yet-consumed teacher taps are scrambled.
                test=b0['hidden_states'].clone()
                a=j[:1]
                block=prepare_blocks(net.config.draft,dict(b0,anchors=a[None],anchor_keep=a[None]>=0))
                before=e.forward(net,b0,block)[:,1]
                test[:,int(a.item()):].neg_()
                after=e.forward(net,dict(b0,hidden_states=test),block)[:,1]
                assert torch.equal(before,after)
            values=dict(late=late,fused=last,history=legal,teacher=answer,
                        prev=prev,target=target,group=torch.full_like(j,part),example=torch.full_like(j,num))
            outputs.append({k:t.contiguous().cpu() for k,t in values.items()})
        if (num+1)%100==0:print(num+1,len(ids),round(time.monotonic()-start,1),flush=True)
    hook.remove()
    flat=e.join(outputs)
    path=home/'vectors.safetensors'
    e.save(path,flat)
    counts=torch.bincount(flat['group']).tolist()
    assert counts[2]==5216
    proof=dict(writer=e.sha(Path(__file__)),bank=bank.meta,model=e.bench.locked_draft('incoai')[1],
               index=index,rows=digest(index),features=e.sha(path),counts=counts,held_ids=sorted(held),
               projected_anchor_and_target=True,withheld_future=True)
    e.atomic_json(home/'receipt.json',proof)
    print('complete',counts,round(time.monotonic()-start,1),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    path=p.parse_args().out
    path.mkdir(exist_ok=False)
    collect(path)
