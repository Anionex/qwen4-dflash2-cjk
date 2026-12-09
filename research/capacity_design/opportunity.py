"""Enumerate legal proposal decisions at every prefix, including after a repair."""
import argparse
from pathlib import Path
import numpy as np
import torch
from specforge.algorithms.objectives.inputs import prepare_blocks
import experiment as e
from factor_data import Bank
from probe_bank import lexicon


@torch.inference_mode()
def measure(bank, model, rec, row, han):
    batch=e.to_device(e.cpu_batch([rec]),'cuda')
    seq=batch['input_ids'][0]
    start=rec.length-rec.supervised
    first={}
    for j,v in enumerate(seq.tolist()):first.setdefault(v,j)
    novelty=torch.tensor([first[v]==j for j,v in enumerate(seq.tolist())],device='cuda')
    positions=torch.arange(start,rec.length-1,device='cuda')
    out=[]
    for a in positions.split(32):
        b=prepare_blocks(model.config.draft,dict(batch,anchors=a[None],anchor_keep=a[None]>=0))
        h=e.forward(model,batch,b)[:,1:]
        y=b.labels[0,:,1:].clamp_min(0)
        mask=b.weights[0,:,1:].bool()
        prev=torch.cat([seq[a,None],y[:,:-1]],dim=1)
        indices=(a[:,None]+torch.arange(1,8,device='cuda')).clamp_max(len(seq)-1)
        assert (seq[indices][mask]==y[mask]).all()
        scores=model.compute_logits(h)
        top=scores.topk(16,-1)
        greedy=model.candidate_selector.greedy_path(candidate_ids=top.indices,unary_logits=top.values,
                         hidden_states=h,anchor_token_ids=seq[a])
        # Keep the same BF16 projection shape as greedy_path, including at near ties.
        sel=torch.stack([model.candidate_selector.score_candidates(candidate_ids=top.indices[:,j],
            unary_logits=top.values[:,j],hidden_states=h[:,j],predecessor_ids=prev[:,j])
            for j in range(7)],dim=1).float()
        match=top.indices.eq(y[...,None])
        truth=sel.masked_fill(~match,-torch.inf).amax(-1)
        alt=sel.masked_fill(match,-torch.inf).amax(-1)
        rank=(sel>truth[...,None]).sum(-1)+1
        chosen=top.indices.gather(-1,sel.argmax(-1,keepdim=True)).squeeze(-1)
        hit=chosen.eq(y)&mask
        cl=(greedy.eq(y)&mask).int().cumprod(1)
        assert torch.equal(hit.int().cumprod(1),cl)
        raw=scores.gather(-1,y[...,None])
        raw_rank=(scores>raw).sum(-1)+1
        out.append(torch.stack([hit,match.any(-1),rank,raw_rank,(alt-truth).nan_to_num(posinf=999),
               han[y],novelty[indices],mask,top.indices[:,:,0]==y],-1).float())
        del scores
    teacher=[]
    for a in positions.split(32):
        logits=model.lm_head(batch[e.HEAD_KEY][0,a]).float()
        assert torch.equal(logits.argmax(1),seq[a+1])
        teacher.append(logits.softmax(-1).amax(1))
    p=torch.cat(teacher)
    slots=torch.arange(len(positions),device='cuda')[:,None]+torch.arange(7,device='cuda')
    return torch.cat([torch.cat(out),p[slots.clamp_max(len(p)-1)][...,None]],dim=-1).cpu().numpy()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--bank',default='stage1200')
    parser.add_argument('--tag',default='opportunity01')
    args=parser.parse_args()
    bank=Bank(e.D/args.bank)
    model=e.model_base()
    han=torch.as_tensor(lexicon(),device='cuda',dtype=torch.bool)
    dest=e.D/args.tag
    dest.mkdir(exist_ok=False)
    reference=e.D/'factor/frontier1200-02/evaluation/base-dev.json'
    baseline={r['id']:r for r in e.read(reference)['rows']}
    rows=[]
    data=[]
    for j,k in enumerate(bank.dev):
        rec=bank.records[k]
        d=bank.rows[k]
        r=baseline[k]
        arr=measure(bank,model,rec,d,han)
        old=np.frombuffer(bytes.fromhex(r['masks']),dtype=np.uint8).reshape(-1,3)
        bits=1<<np.arange(7)
        assert np.array_equal((old[:,0,None]&bits>0).cumprod(1),arr[:,:,0].cumprod(1))
        for col,idx in [(1,8),(2,1)]:
            assert np.array_equal(old[:,col,None]&bits>0,arr[:,:,idx].astype(bool)&arr[:,:,7].astype(bool))
        assert np.max(np.abs(arr[r['offsets'],0,9]-[a[1] for a in d['visits']]))<3.e-5
        rows.append(dict(id=k,response=d['response'],lang=rec.lang,scenario=rec.scenario,
                         n=len(arr),checks=r['counts']['checks'],offsets=r['offsets']))
        data.append(arr)
        if j%10==0:print(j+1,k,len(arr),flush=True)
    path=dest/'decisions.npz'
    np.savez_compressed(path,x=np.concatenate(data))
    e.atomic_json(dest/'summary.json',dict(rows=rows,split='validation',bank=bank.meta['valid'],
        checkpoint=e.bench.locked_draft('incoai')[1],script=e.sha(Path(__file__)),base=e.sha(reference),
        decisions=e.sha(path),columns=['hit','covered','selector_rank','raw_rank','gap','han',
                                       'novel','valid','raw_hit','pmax']))
    print('complete',len(rows),flush=True)

if __name__=='__main__':main()
