"""Fixed reference opportunities plus independent walks, on complete live prefixes."""
import argparse,json,time,gc,os,hashlib,random,sys
from pathlib import Path
from collections import defaultdict,Counter
from contextlib import nullcontext
import torch
from safetensors.torch import load_file
import numpy as np
from specforge.algorithms.objectives.inputs import prepare_blocks
import experiment as e
from factor_data import Bank,digest
import factor_model as fm
from factor_train import ARMS
from validation_prefix import evaluate_trace
from probe_bank import lexicon

def restore(root,arm,step,spec):
    wide=ARMS[arm][0]
    home=root/arm
    meta=e.read(home/'final.json')
    assert meta['identity']==digest(spec) and meta['schedule']==spec['schedule']['sha256']
    assert meta['log']==e.sha(home/'progress.jsonl')
    rec,=[d for d in meta['checkpoints'] if d['step']==step]
    path=home/f'step-{step:04}.safetensors'
    assert e.sha(path)==rec['sha256']
    m=fm.model()
    fm.install(m,wide,spec['seed'])
    m.load_state_dict(load_file(path),strict=True)
    m.eval().requires_grad_(False)
    return m,rec

def summarize(rows):
    groups=defaultdict(list)
    for r in rows:
        for k in ('all',r['lang'],'actual-'+r['response'],'context-'+r['bucket'],r['lang']+'-'+r['bucket']):
            groups[k].append(r)
    def one(part):
        counts=Counter()
        for row in part:counts.update(row['counts'])
        n=counts['fixed']
        f=counts['focus']
        return dict(rows=len(part),tokens=counts['tokens'],al=counts['tokens']/counts['checks'],
            hit=counts['hit']/n,hit2=counts['hit2']/counts['two'] if counts['two'] else None,
            accepted=counts['accepted']/n,coverage=counts['coverage']/n,raw=counts['raw']/n,
            kl=counts['kl']/n if 'kl' in counts else None,focus=f,
            focus_hit=counts['f_hit']/f if f else None,focus_cov=counts['f_coverage']/f if f else None)
    return {k:one(v) for k,v in groups.items()}

@torch.no_grad()
def row(m,rec,d,lex,chunk=32,walk=True):
    batch=e.to_device(e.cpu_batch([rec]),'cuda')
    seq=batch['input_ids'][0].cpu().tolist()
    start=rec.length-rec.supervised
    offsets=[v[0] for v in d['visits']]
    firsts=torch.tensor(offsets,device='cuda')+start
    positions=torch.arange(start,rec.length-1,device='cuda') if walk else firsts
    hits=[]
    kls=[]
    scores=[]
    flags=(1<<torch.arange(7,device='cuda')).view(1,7,1)
    for a in positions.split(chunk):
        local=dict(batch,anchors=a[None],anchor_keep=torch.ones_like(a[None],dtype=torch.bool))
        b=prepare_blocks(m.config.draft,local)
        h=e.forward(m,batch,b)[:,1:]
        z=m.compute_logits(h)
        top=z.topk(16,dim=-1)
        path=m.candidate_selector.greedy_path(candidate_ids=top.indices,unary_logits=top.values,
             hidden_states=h,anchor_token_ids=b.input_ids.view(-1,8)[:,0])
        y=b.labels[0,:,1:]
        mask=b.weights[0,:,1:].bool()
        assert torch.equal(y[:,0],batch['input_ids'][0,a+1])
        flags3=torch.stack((path==y,top.indices[:,:,0]==y,(top.indices==y[...,None]).any(-1)),-1)
        hits.append(((flags3&mask[...,None])*flags).sum(1).to(torch.uint8))
        t=m.lm_head(batch[e.HEAD_KEY][0,a]).float()
        lp=t.log_softmax(-1)
        p=lp.exp()
        kls.append((p*(lp-z[:,0].log_softmax(-1))).sum(-1))
        scores.append(torch.stack((t.argmax(-1),p.amax(-1),y[:,0]),-1))
        del z,t,p,lp
    masks=torch.cat(hits).cpu().numpy()
    idx=np.array(offsets if walk else range(len(offsets)))
    truth=torch.cat(scores).cpu().numpy()[idx]
    conf=np.asarray([v[1] for v in d['visits']])
    max_diff=float(abs(truth[:,1]-conf).max())
    assert max_diff<3e-5 and np.array_equal(truth[:,0],truth[:,2]),(rec.id,max_diff)
    focus=np.array([v[4] for v in d['visits']],dtype=bool)
    cls=masks[idx]
    first=(cls&1).astype(bool)
    f=first[focus]
    first2=(cls[:,0]&3)==3
    avail=(np.array(offsets)+2<rec.supervised)
    accepted=np.stack([((cls[:,0]&((1<<k)-1))==((1<<k)-1)) for k in range(1,8)],axis=1).sum(1)
    native=np.array([min(v[3],rec.supervised-1-v[0]) for v in d['visits']])
    tr=dict(id=rec.id,lang=rec.lang,scenario=rec.scenario,prompt_tokens=start,tokens=rec.supervised,
            masks=masks.tobytes().hex())
    checks=evaluate_trace(tr,rec.supervised)['verifies'] if walk else len(idx)
    prefix_kl=torch.cat(kls).cpu().numpy()[idx]
    zh_answer=d['response']=='zh'
    first_han=np.array([bool(lex[seq[start+j+1]]) for j in offsets])
    counts=dict(fixed=len(idx),tokens=rec.supervised,checks=checks,hit=int(first[:,0].sum()),
               raw=int(first[:,1].sum()),coverage=int(first[:,2].sum()),hit2=int(first2.sum()),two=int(avail.sum()),
               accepted=int(accepted.sum()),focus=int(focus.sum()),f_hit=int(f[:,0].sum()),f_raw=int(f[:,1].sum()),
               f_coverage=int(f[:,2].sum()),kl=float(prefix_kl.sum(dtype=np.float64)),
               f_kl=float(prefix_kl[focus].sum(dtype=np.float64)),han=int(first_han.sum()),
               han_hit=int(first[first_han,0].sum()),changed_acceptance=int((native!=accepted).sum()))
    return dict(id=rec.id,lang=rec.lang,response=d['response'],scenario=rec.scenario,source=d.get('source',''),
                bucket='short' if rec.length<=4096 else 'medium' if rec.length<=16384 else 'long',
                counts=counts,max_conf_error=max_diff,offsets=offsets,focus=np.packbits(focus).tobytes().hex(),
                fixed=cls.tobytes().hex(),masks=tr['masks'] if walk else None)

@torch.no_grad()
def assess(m,bank,ids,lex,out,meta,walk=True):
    start=time.monotonic()
    result=[]
    for k in ids:
        result.append(row(m,bank.records[k],bank.rows[k],lex,walk=walk))
    summary=summarize(result)
    obj=dict(**meta,driver=e.sha(Path(__file__)),n=len(ids),ids=digest(ids),time=time.monotonic()-start,
          independent_walk=walk,summary=summary,rows=result,sha256=digest(result))
    e.atomic_json(out,obj)
    if 'zh' in summary:
        m0=summary['zh']
        print(out.stem,'zh',[round(m0[k],5) for k in ('al','hit','hit2','kl','focus_cov','focus_hit')],
               'overall',round(summary['all']['al'],5),'sec',round(obj['time'],2),flush=True)
    return obj

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--tag',required=True)
    p.add_argument('--steps',nargs='+',type=int)
    p.add_argument('--arms',nargs='+')
    p.add_argument('--fit',type=int,default=0)
    a=p.parse_args()
    root=e.D/'factor'/a.tag
    spec=e.read(root/'protocol.json')
    bank=Bank(e.D/spec['bank'])
    assert bank.meta==spec['bank_receipt']
    assert spec['code']['factor_model.py']==e.sha(Path(fm.__file__))
    dest=root/'evaluation'
    dest.mkdir(exist_ok=True)
    ids=bank.dev
    lex=lexicon().tolist()
    train=sorted(bank.train,key=lambda x:digest(['checktrain',x]))[:a.fit]
    def run(m,name,meta):
        for cohort,selection in [('dev',ids),('training',train)]:
            if not selection:continue
            out=dest/(name+'-'+cohort+'.json')
            bundle=dict(**meta,bank=bank.meta,protocol=digest(spec),cohort=cohort)
            if out.exists():
                data=e.read(out)
                assert all(data[k]==v for k,v in bundle.items()) and data['sha256']==digest(data['rows'])
                assert data['driver']==e.sha(Path(__file__)) and data['ids']==digest(selection)
            else:assess(m,bank,selection,lex,out,bundle)
    base=e.model_base()
    run(base,'base',dict(checkpoint=e.bench.locked_draft('incoai')[1],step=0,arm='base'))
    del base
    for step in a.steps or spec['checkpoints']:
        for arm in a.arms or spec['arms']:
            m,rec=restore(root,arm,step,spec)
            run(m,f'{arm}-{step}',dict(checkpoint=rec['sha256'],step=step,arm=arm))
            del m
            gc.collect()
    print('complete',flush=True)

if __name__=='__main__':main()
