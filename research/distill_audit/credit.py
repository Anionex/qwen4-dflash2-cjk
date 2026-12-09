"""Exposure and detached D-PACE credit at fixed weights. No backward pass."""
from collections import Counter
import numpy as np
from analyze import load,get,read,dump,bank,W,S,OUT,G,R

def exposure(rows,m):
    vocab=R.vocabulary()
    lex=np.array([bool(R.HAN.search(vocab.get(i,b'').decode('utf8','replace'))) for i in range(248320)])
    schedule=read(S/'kl/C/schedule.json')
    replay=bank('replay')
    C=bank('C')
    n=len(m['slot'])
    norms=np.zeros(n)
    sampled_new=np.zeros(n,dtype=bool)
    teacher_new=np.zeros(n,dtype=bool)
    zh=np.zeros(n,dtype=bool)
    synth=zh.copy()
    unique=set()
    unique_first=set()
    aggregates=Counter()
    for key,row in C.items():
        r=replay[key]
        assert r['sampling']['temperature']==1 and r['sampling']['top_p']==.95 and r['sampling']['top_k']==20
        assert r['sampling']['max_new_tokens']==384 and len(r['output_ids'])==row['assistant_tokens']
        aggregates['all_tokens']+=row['assistant_tokens']
        if row['lang']=='zh':
            aggregates['zh_tokens']+=row['assistant_tokens']
            aggregates['zh_han']+=int(lex[r['output_ids']].sum())
            aggregates['zh_'+R.output_language(r['text'])]+=1
            if r['source']=='synthetic/train':aggregates['zh_synth_tokens']+=row['assistant_tokens']
    start=0
    for i,l,g,count in rows:
        positions=slice(start,start+count)
        u=schedule[int(g)-1]
        v,=[r for r in u if r['id']==i]
        assert count==v['prediction_slots']
        assert v['anchors']==(m['offset'][positions][m['slot'][positions]==1]+v['prompt_tokens']).tolist()
        norms[positions]=1/(len(u)*len(v['anchors']))
        zh[positions]=l=='zh'
        rec=replay[i]
        synth[positions]=rec['source']=='synthetic/train'
        if l=='zh':
            earliest={x:-1 for x in rec['prompt_ids']}
            for a,x in enumerate(rec['output_ids']):earliest.setdefault(x,a)
            for j in range(start,start+count):
                pos=int(m['offset'][j]+m['slot'][j])
                y=int(m['sampled'][j])
                t=int(m['target'][j])
                assert rec['output_ids'][pos]==y
                unique.add((i,pos))
                if m['slot'][j]==1:unique_first.add((i,pos))
                sampled_new[j]=earliest[y]>=pos
                teacher_new[j]=earliest.get(t,10**6)>=pos
        start+=count
    assert start==n==664884 and int(zh.sum())==374450
    assert np.isclose(norms[m['slot']==1].sum(),500)
    aggregates.update(zh_unique=len(unique),zh_first_unique=len(unique_first))
    return dict(zh=zh,synth=synth,first=m['slot']==1,second=m['slot']==2,
        sampled_han=lex[m['sampled'].astype(int)],teacher_han=lex[m['target'].astype(int)],
        sampled_new=sampled_new,teacher_new=teacher_new,norm=norms),dict(aggregates)

def audit(base,m,x):
    z=x['zh']
    synthetic=x['synth']
    first=x['first']
    new=z&x['teacher_han']&x['teacher_new']
    actual=z&x['sampled_han']&x['sampled_new']
    high=m['pmax']>=.90
    miss=base['hit']==0
    out=base['covered']==0
    agree=m['target']==m['sampled']
    gate=m['gate']==1
    raw_coverage=m['covered']==1
    credit=x['norm']*m['credit']
    # For untempered forward KL only, the gradient w.r.t. the logits is q - p.
    # This is its analytical L1 norm, before the network Jacobian and selector.
    grad=2*credit*(1-m['overlap'])
    flat_grad=2*x['norm']*(1-m['overlap'])
    # A reference predecessor agrees with the greedy path up to the first
    # disagreement. Reachability is always conditional on the sampled anchor.
    def uninterrupted(good):
        idx=np.arange(first.size)
        start=np.maximum.accumulate(np.where(first,idx,0))
        prior_bad=np.r_[-1,np.maximum.accumulate(np.where(good,-1,idx))[:-1]]
        return prior_bad<start
    greedy=uninterrupted(agree)
    reached=uninterrupted(agree&(m['hit']==1))
    assert np.all(reached[first]) and np.all(~reached|greedy)
    targetgrad=credit*np.abs(m['pmax']-np.exp(m['logp']))
    total=credit.sum()
    groups={'all':np.ones_like(z),'first':first,'zh':z,'zh_long':z&synthetic,'zh_short':z&~synthetic,
            'zh_actual_novel':actual,'zh_teacher_novel':new,'zh_novel_hi':new&high,
            'zh_novel_hi_out':new&high&out,'zh_novel_out':new&out,
            'zh_high_out':z&high&out,'zh_novel_miss':new&miss,'zh_novel_hi_miss':new&high&miss,
            'zh_novel_hi_hit':new&high&~miss,'zh_novel99_out':new&(m['pmax']>=.99)&out,
            'zh_easy':z&~miss,'zh_miss':z&miss,'zh_out':z&out,'zh_disagree':z&~agree,
            'zh_novel_long':new&synthetic,'zh_novel_short':new&~synthetic,
            'zh_short_novel_miss':new&~synthetic&miss,'zh_neutral':z&~x['sampled_han'],
            'zh_after_branch':z&~greedy,'zh_after_failed_or_changed':z&~reached,
            'zh_still_reachable':z&reached,'zh_reachable_miss':z&reached&(m['hit']==0),
            'zh_reachable_out':z&reached&~raw_coverage}
    def describe(f):
        if not f.any():return {'n':0}
        means=dict(agreement=agree,gate=gate,teacher_in=raw_coverage,teacher_in_gate_off=raw_coverage&~gate,
                 teacher_out_gate_on=~raw_coverage&gate,teacher_miss=1-m['hit'],teacher_p=m['pmax'],
                 hard_p=m['hard_p'],logp=m['logp'],kl=m['kl'],overlap=m['overlap'],credit=m['credit'],
                 gate_diff=(gate!=raw_coverage),wrong_label_and_gate=gate&~agree,
                 teacher_han=x['teacher_han'],sampled_han=x['sampled_han'],new=new,actual=actual)
        return dict(n=int(f.sum()),slot_fraction=float(f.mean()),credit_share=float(credit[f].sum()/total),
             no_dpace_share=float(x['norm'][f].sum()/x['norm'].sum()),grad_share=float(grad[f].sum()/grad.sum()),
             flat_grad_share=float(flat_grad[f].sum()/flat_grad.sum()),
             targetgrad_share=float(targetgrad[f].sum()/targetgrad.sum()),
             kl_loss_share=float((credit[f]*m['kl'][f]).sum()/(credit*m['kl']).sum()),
             **{k:float(a[f].mean(dtype=np.float64)) for k,a in means.items()})
    stats={k:describe(f) for k,f in groups.items()}
    stats.update({k+'_1':describe(f&first) for k,f in groups.items() if k!='first'})
    stats.update({'zh_slot_'+str(i):describe(z&(m['slot']==i)) for i in range(1,8)})
    stats.update({'zh_hard_'+str(i):describe(z&first&f) for i,f in enumerate(
        [m['hard_p']<.01,m['hard_p']>=.9,~gate,raw_coverage&~gate,~raw_coverage&gate])})
    return stats

if __name__=='__main__':
    import sys
    rows,base=load('credit','init')
    x,counts=exposure(rows,base)
    result=dict(data=counts,init=audit(base,base,x))
    if 'init-only' not in sys.argv:
        rows,states=get('credit')
        result['kl']=audit(base,states['kl'],x)
    dump('credit-summary',result)
    print(counts)
    for k in ['zh','zh_1','zh_long','zh_actual_novel_1','zh_teacher_novel_1','zh_novel_hi_out_1','zh_novel_miss_1','zh_hard_0','zh_hard_1']:
        r=result['init'][k]
        print(k,r['n'],[round(r[i],5) for i in ('credit_share','grad_share','credit','gate','agreement','new')])
