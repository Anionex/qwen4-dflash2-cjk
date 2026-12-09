"""Score pre-registered anchors across all 96 scene clusters, without reselecting examples."""
import functools
from pathlib import Path
import collections, sys, json, time, hashlib, gc
import torch
import numpy as np
from torch.nn.utils.rnn import pad_sequence
import experiment as e
from common import read_rows, token_hash
from train_data import index_records,cpu_batch,to_device
from specforge.algorithms.objectives.inputs import prepare_blocks
from probe_bank import lexicon
from factor_data import digest
import factor_model as fm
from cross96 import DIGEST
from factor_eval import restore

HOME=e.D/'cross96'
PLAN='5b9cfed2dc5a42a6434ca8b704a3e5e4fbe765ee6a18ca0fabca8318d59d7ca9'
def load_rows():
    r=e.read(HOME/'recipe.json')
    s=e.read(HOME/'summary.json')
    assert r['fields']['split']=='capacity_diagnostic' and r['fields']['scenes']==DIGEST
    assert r['fields']['prompts_sha256']==PLAN and r['sha256']==s['recipe']
    assert r['fields']['teacher']==e.LOCK['teacher']['revision']
    assert r['fields']['draft']['weights_sha256']==e.bench.locked_draft('incoai')[1]
    for name in ('features','qa','responses'):
        assert e.sha(HOME/(name+'.jsonl'))==s['sha256'][name]
    index=index_records(HOME/'features.jsonl',e.draft_config(),soft=True,bindings_sha256=e.BIND_SHA)
    vocab=lexicon().tolist()
    rows=[]
    for entry,q,raw in zip(index,read_rows(HOME/'qa.jsonl'),read_rows(HOME/'responses.jsonl'),strict=True):
        assert entry.id==q['id']==raw['id'] and entry.ids_hash==q['input_sha256']
        states=raw['prompt_ids']+raw['output_ids'][:q['kept']]
        cut=len(raw['prompt_ids'])
        assert len(states)==entry.length and token_hash(states)==entry.ids_hash
        earliest={}
        for i,z in enumerate(states):earliest.setdefault(z,i)
        d=dict(id=entry.id,scene=raw['scene'],task=raw['scenario'],question=raw['input_lang'],
               requested=entry.lang,response=q['response_lang'],prompt_tokens=cut,tokens=entry.supervised,
               offsets=[],focus=[],han=[],new_han=[],ref_accept=[],prob=[])
        for step in q['steps']:
            off=step['offset']
            if off+1>=entry.supervised:continue
            y=states[cut+off+1]
            assert y==(step['path'][1] if step['accepted'] else step['bonus'])
            new=earliest[y]>cut+off and vocab[y]
            conf=step['teacher_pmax'][0]
            d['offsets'].append(off)
            d['focus'].append(int(new and conf>=.9))
            d['han'].append(int(vocab[y]))
            d['new_han'].append(int(new))
            d['ref_accept'].append(min(step['accepted'],entry.supervised-1-off))
            d['prob'].append(conf)
        assert d['offsets']
        rows.append((entry,d))
    assert len(rows)==768 and len(set(d['scene'] for r,d in rows))==96
    return sorted(rows,key=lambda pair:(len(pair[1]['offsets']),pair[0].length,pair[0].id))

def pack(rows):
    batch=cpu_batch([r for r,d in rows])
    starts=[torch.tensor(d['offsets'])+d['prompt_tokens'] for _,d in rows]
    j=pad_sequence(starts,batch_first=True)
    keep=j>0
    batch.update(anchors=j,anchor_keep=keep)
    return to_device(batch,'cuda')

@torch.no_grad()
def batch_eval(m,b,rows):
    anchors=b['anchors']
    keep=b['anchor_keep']
    blk=prepare_blocks(m.config.draft,b)
    hidden=e.forward(m,b,blk).reshape(*anchors.shape,8,2048)
    h=hidden[keep][:,1:]
    y=blk.labels[keep][:,1:]
    valid=blk.weights[keep][:,1:].bool()
    prev=blk.input_ids.reshape(*anchors.shape,8)[keep][:,0]
    t=b[e.HEAD_KEY][torch.arange(len(anchors),device='cuda')[:,None],anchors][keep]
    stats=[]
    for v,a,p,mask,teacher in zip(h.split(48),y.split(48),prev.split(48),valid.split(48),t.split(48),strict=True):
        scores=m.compute_logits(v)
        top=scores.topk(16,-1)
        pred=m.candidate_selector.greedy_path(candidate_ids=top.indices,unary_logits=top.values,
            hidden_states=v,anchor_token_ids=p)
        ok=pred.eq(a)&mask
        accepted=ok.long().cumprod(1).sum(1)
        label=a[:,0]
        lp=m.lm_head(teacher).float().log_softmax(-1)
        teacher_p=lp.exp()
        raw=scores[:,0]
        cand=top.indices[:,0]
        sel=m.candidate_selector.score_candidates(candidate_ids=cand,unary_logits=top.values[:,0],
                    hidden_states=v[:,0],predecessor_ids=p).float()
        target=cand==label[:,None]
        margin=sel.masked_fill(~target,-torch.inf).amax(1)-sel.masked_fill(target,-torch.inf).amax(1)
        table=torch.stack([accepted,top.indices[:,0,0]==label,target.any(1),
                teacher_p.amax(1),lp.argmax(1)==label,(teacher_p*(lp-raw.log_softmax(-1))).sum(1),
                (raw>raw.gather(1,label[:,None])).sum(1)+1,margin.masked_fill(~target.any(1),0)],dim=1)
        stats.append(table)
    x=torch.cat(stats).cpu().numpy()
    assert np.isfinite(x).all() and (x[:,4]==1).all()
    prob=np.asarray([p for _,d in rows for p in d['prob']])
    assert np.max(abs(x[:,3]-prob))<3e-5
    return x

def summary(rows,x):
    groups=collections.defaultdict(list)
    j=0
    for rec,d in rows:
        k=j+len(d['offsets'])
        part=x[j:k]
        j=k
        q=d['question']+'-'+d['task']
        focus=np.array(d['focus'],dtype=bool)
        if d['requested']=='zh' and d['response']=='zh' and focus.any():groups[q].append(part[focus])
        if d['requested']==d['response']:groups[d['requested']].append(part)
    assert j==len(x)
    out={}
    for key,lst in groups.items():
        u=np.concatenate(lst)
        out[key]=dict(n=len(u),hit=float(np.mean(u[:,0]>0)),hit2=float(np.mean(u[:,0]>=2)),
                      raw=float(u[:,1].mean()),coverage=float(u[:,2].mean()),mean_accepted=float(u[:,0].mean()),
                      kl=float(u[:,5].mean()))
    return out

@torch.inference_mode()
def evaluate(m,rows,batches,out,config):
    clock=time.monotonic()
    arr=np.concatenate([batch_eval(m,b,p) for b,p in batches])
    report=summary(rows,arr)
    profile={k:np.mean([g[k] for t,g in report.items() if '-' in t]).item() for k in ('coverage','hit','hit2')}
    path=out.with_suffix('.npz')
    with path.open('wb') as f:np.savez_compressed(f,values=arr)
    result=dict(config=config,summary=report,primary=profile,sha=e.sha(path),secs=time.monotonic()-clock)
    e.atomic_json(out.with_suffix('.json'),result)
    print(out.name,'focus',[round(profile[k],6) for k in ('coverage','hit')],'all',
             [round(report[k]['hit'],6) for k in ('zh','en')],round(result['secs'],1),flush=True)
    return result

def main():
    rows=load_rows()
    dest=e.D/'cross-results'
    dest.mkdir(exist_ok=True)
    spec=dict(recipe=e.sha(HOME/'recipe.json'),script=e.sha(Path(__file__)),chunk=48,batch=6,
        columns=['accepted','raw','coverage','pmax','argmax_matches','kl','rank','selection_gap_if_covered'],
        rows=[d for r,d in rows])
    if (dest/'layout.json').exists():assert e.read(dest/'layout.json')==spec
    else:e.atomic_json(dest/'layout.json',spec)
    layout=e.sha(dest/'layout.json')
    batches=[]
    for i in range(0,len(rows),6):
        part=rows[i:i+6]
        batches.append((pack(part),part))
    print('bank',len(rows),len(batches),torch.cuda.memory_allocated(),flush=True)
    base=e.model_base()
    if not (dest/'base.json').exists():
        evaluate(base,rows,batches,dest/'base',dict(layout=layout,weights=e.bench.locked_draft('incoai')[1]))
    else:
        doc=e.read(dest/'base.json')
        assert doc['config']['layout']==layout and e.sha(dest/'base.npz')==doc['sha']
    del base
    for tag in sys.argv[1:]:
        folder=e.D/'factor'/tag
        protocol=e.read(folder/'protocol.json')
        for arm in protocol['arms']:
            step=protocol['steps']
            dst=dest/(tag+'-'+arm)
            if dst.with_suffix('.json').exists():
                old=e.read(dst.with_suffix('.json'))
                assert old['sha']==e.sha(dst.with_suffix('.npz')) and old['config']['protocol']==digest(protocol)
                continue
            m,rec=restore(folder,arm,step,protocol)
            evaluate(m,rows,batches,dst,dict(layout=layout,protocol=digest(protocol),weights=rec['sha256'],
                     arm=arm,seed=protocol['seed'],width=9216 if arm in 'CD' else 6144))
            del m
            gc.collect()
    print('complete',flush=True)
if __name__=='__main__':main()
