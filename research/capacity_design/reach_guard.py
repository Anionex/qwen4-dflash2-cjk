"""Paired loss ablation at the first two *visited* proposal slots of the base draft.

No labels enter the draft forward. Match the original continuous-window schedule,
including its base loss, clipping, seed and optimizer. All additional computations
are training-only. Both ablation arms share the same correction coefficient.
"""
import argparse
from collections import Counter
import gc
import json
import math
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from specforge.algorithms.objectives.inputs import prepare_blocks
import experiment as e
import factor_data as fd
import factor_model as fm
import windows
from long_schedule import evaluate


def make_labels(bank, visits):
    # Only use original IncoAI acceptance counts from training receipts.
    states = []
    for v in visits:
        row = bank.rows[v['id']]
        old = {q[0]+row['prompt_tokens']:q[3] for q in row['visits']}
        states.append([old.get(j, -1) for j in v['anchors']])
    return torch.nn.utils.rnn.pad_sequence([torch.tensor(v) for v in states],
                 batch_first=True,padding_value=-1).to('cuda')


def margins(m, h, prev, y):
    # If the target enters the top 16, it must compete against the strongest
    # fifteen remaining unary candidates. Admission uses the sixteenth rival.
    z = m.compute_logits(h)
    competitors = z.detach().scatter(1, y[:,None], -torch.inf).topk(16,-1).indices
    choices = torch.cat((y[:,None],competitors),1)
    u = z.gather(1,choices)
    s = m.candidate_selector.score_candidates(candidate_ids=choices[:,:16],unary_logits=u[:,:16],
            hidden_states=h,predecessor_ids=prev).float()
    return u[:,0]-u[:,-1],s[:,0]-s[:,1:].amax(1)


def measure(rt, b, old, i, steps, original, check):
    m = rt.draft_model
    saved = []
    handle = m.register_forward_hook(lambda module,inputs,output:saved.append(output.hidden_states))
    try:
        num,den,rate,stats = original(rt,b,i,steps)
    finally:
        handle.remove()
    assert len(saved)==1
    anchors,keep = b['anchors'], b['anchor_keep']
    h = saved[0].reshape(*anchors.shape,8,2048)[:,:,1:3]
    with torch.no_grad():
        blocks = prepare_blocks(m.config.draft,b)
        labels = blocks.labels[:,:,1:3]
        ok = blocks.weights[:,:,1:3].bool() & keep.unsqueeze(-1)
        j = torch.arange(2,device=old.device)
        failed = ok & (old[...,None]==j)
        protected = ok & (old[...,None]>j)
        active = failed | protected
        prev = torch.stack((b['input_ids'].gather(1,anchors),labels[:,:,0]),-1)
        if check:
            assert torch.equal(ok[...,0],keep) and bool((old[~keep]==-1).all())
            assert torch.equal(labels[...,0][keep],b['input_ids'].gather(1,anchors+1)[keep])
            assert not bool((active & (old[...,None]<0)).any())
            assert not bool((protected & failed).any())
            # Removing privileged readout targets cannot alter the proposals.
            ablated = {k:v for k,v in b.items() if k!=e.HEAD_KEY}
            test = e.forward(m,ablated,blocks).reshape(*anchors.shape,8,2048)[:,:,1:3]
            assert torch.equal(test[active],h.detach()[active])
            ax = anchors[...,None]+j
            states = b[e.HEAD_KEY][torch.arange(len(old),device=old.device)[:,None,None],ax.clamp_max(b['input_ids'].shape[1]-1)]
            assert torch.equal(m.lm_head(states[active]).argmax(-1),labels[active])
    if not bool(active.any()):
        return num, num*0, num*0, den, rate, stats, [0,0,0,0]
    cutoff, top = margins(m,h[active],prev[active],labels[active])
    # A robust linear tail avoids squared losses on large, ambiguous misses.
    # At admitted positions the admission term saturates rapidly.
    near = F.softplus((.25-cutoff)*2)*.5 + F.softplus((.25-top)*2)*.5
    # Keep a bounded, nonzero restoring gradient when an old hit has fallen far behind.
    stabilizer = F.softplus(.5-cutoff) + F.softplus(.5-top)
    weights = keep.sum(1).clamp_min(1).float().reciprocal()[:,None,None].expand_as(active)[active]
    fix_mask = failed[active]
    fix = (near*weights*fix_mask).sum()
    retain = (stabilizer*weights*~fix_mask).sum()
    counts = torch.cat((failed.sum((0,1)),protected.sum((0,1)))).tolist()
    return num,fix,retain,den,rate,stats,counts


def calibrate(bank,base):
    visits = []
    for i in bank.calibration:
        d=bank.rows[i]
        a=d['prompt_tokens']
        visits.append(dict(id=i,anchors=list(range(a,a+min(base['width'],d['assistant_tokens']-1)))))
    m=fm.model()
    rt=windows.runtime(m,base['width'],base['batch'],base['terms']['B'])
    b=windows.pack(bank,visits)
    num,fix,retain,den,rate,_,counts=measure(rt,b,make_labels(bank,visits),0,base['steps'],windows.step,True)
    assert math.isclose(rate,base['cal']['rate'],rel_tol=1e-5)
    params=[p for p in m.backbone.parameters() if p.requires_grad]
    def gradnorm(val):
        v=torch.autograd.grad(val/den,params,retain_graph=True,allow_unused=True)
        return float(sum(x.float().square().sum() for x in v if x is not None).sqrt())
    a,b,c=map(gradnorm,(num,fix,retain))
    assert min(a,b,c)>0 and math.isfinite(a+b+c)
    # Four held-out responses may contain very few close, correct decisions.
    # Bound the multiplier on any such event to twice that on a correction.
    return dict(base_norm=a,fix_norm=b,protect_norm=c,fix_scale=.5*a/b,protect_scale=min(.5*a/c,a/b),
                counts=counts,rows=bank.calibration,teacher_projection=True,without_head_equal=True)


def run(bank, plan, parent, tag, use_guard, check):
    cal = calibrate(bank,parent)
    print('calibration',cal,flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    if check:return
    folder=e.D/'factor'/tag
    spec=dict(parent,tag=tag,paired_parent=fd.digest(parent),paired_tag=parent['tag'],
              code=dict(parent['code']),repair=cal,protect=use_guard)
    spec['code'][Path(__file__).name]=e.sha(Path(__file__))
    folder.mkdir(parents=True,exist_ok=False)
    e.atomic_json(folder/'protocol.json',spec)
    e.atomic_json(folder/'schedule.json',plan)
    step = windows.step
    counts=Counter()
    def augment(rt,b,i,total):
        visits=plan[i]
        assert b['anchors'].tolist()==[v['anchors'] for v in visits]
        original,fix,retain,den,rate,stats,n = measure(rt,b,make_labels(bank,visits),i,total,step,i==0)
        value=original+cal['fix_scale']*fix
        if use_guard:value=value+cal['protect_scale']*retain
        assert torch.isfinite(value)
        counts.update(dict(zip(('first_error','second_error','first_correct','second_correct'),n)))
        if (i+1)%100==0 or i==0:
            print('loss',i+1,[round(float(t.detach()/den),6) for t in (original,fix,retain)],dict(counts),flush=True)
        return value,den,rate,stats
    # Keep the exact same optimizer, learning-rate schedule and checkpoint code.
    with patch.object(windows,'step',augment):
        windows.run(bank,folder,'B',spec['terms']['B'],plan,spec)
    e.atomic_json(folder/'reach.json',dict(counts=counts,protocol=fd.digest(spec)))
    gc.collect()
    torch.cuda.empty_cache()
    evaluate(folder,spec,bank)
    print('complete',tag,flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--match',default='coverage6400-03')
    p.add_argument('--tag',required=True)
    p.add_argument('--protect',action='store_true')
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    src=e.D/'factor'/a.match
    spec=e.read(src/'protocol.json')
    assert e.sha(e.BIND)==e.BIND_SHA and e.sha(e.BASE/'model.safetensors')==e.bench.locked_draft('incoai')[1]
    for key,checksum in spec['code'].items():assert e.sha(Path(__file__).parent/key)==checksum,key
    assert spec['arms']==['B'] and spec['bank']=='stage2400'
    bank=fd.Bank(e.D/spec['bank'])
    assert bank.meta==spec['bank_receipt']
    plan=e.read(src/'schedule.json')
    assert fd.digest(plan)==spec['schedule']['sha256']
    assert not set(bank.calibration+bank.dev)&{v['id'] for part in plan for v in part}
    run(bank,plan,spec,a.tag,a.protect,a.check)


if __name__=='__main__':
    main()
