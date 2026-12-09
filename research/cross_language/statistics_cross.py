"""Paired scene bootstrap and descriptive standardization of teacher difficulty."""
from collections import defaultdict
from itertools import product
from bisect import bisect_right
import numpy as np

from records import LANG,NATURAL,TASKS,need

CONF=[.2,.4,.6,.8,.9]
METRICS=('hit','first_raw','covered','outside','inside','pmax','margin','entropy','overlap','kl',
         'candidate_mass','selector_overlap','draft_p_target','draft_margin','top16_mass','near_teacher',
         'recover','regress','top1_tie','outside_128','target_p_chosen','regret','rank1_tie','absent_mass')
UMETRICS=('uniform_hit','uniform_raw','uniform_covered','uniform_outside','uniform_inside','pmax','margin','entropy')

def describe(rows,metrics=METRICS):
    if not rows:return {'n':0}
    stats=dict(n=len(rows),scenes=len(set(r['scene'] for r in rows)))
    stats.update({k:sum(r[k] for r in rows)/len(rows) for k in metrics})
    stats['p90']=sum(r['pmax']>=.9 for r in rows)/len(rows)
    stats['p50below']=sum(r['pmax']<.5 for r in rows)/len(rows)
    if 'hit' in metrics:
        stats['median_rank']=float(np.median([r['draft_rank'] for r in rows]))
        stats['rank_p90']=float(np.quantile([r['draft_rank'] for r in rows],.9))
        stats['hit_given_covered']=stats['hit']/stats['covered'] if stats['covered'] else None
    return stats

def requests(rows):
    def tot(k):return sum(r[k] for r in rows)
    n=len(rows)
    return dict(prompts=n,language_ok=tot('language_ok'),exact_copies=sum(r['exact_copy'] is True for r in rows),
        cap=tot('at_cap'),tokens=tot('tokens'),rounds=tot('rounds'),accepted=tot('correct'),proposed=tot('proposed'),
        input_mean=tot('prompt_count')/n,acceptance=tot('correct')/tot('proposed'),al=tot('tokens')/tot('rounds'),
        first=tot('first')/tot('rounds'),two=tot('two')/tot('rounds'),tail=tot('tail'))

def cells(req,positions):
    g=defaultdict(list)
    for x in req:g[x['scenario'],x['input_lang'],x['lang']].append(x)
    by=defaultdict(list)
    for x in positions:by[x['scenario'],x['input_lang'],x['lang']].append(x)
    out={}
    for key,r in sorted(g.items()):
        pp=by[key]
        first=[x for x in pp if x['slot']==1]
        text=[x for x in first if x['lex']]
        new=[x for x in text if x['kind']=='novel']
        seen=[x for x in text if x['kind']=='seen']
        pool=[x for x in pp if 'uniform_hit' in x and x['kind']=='novel']
        out['/'.join(key)]=dict(requests=requests(r),first=describe(first),text=describe(text),
            novel=describe(new),seen=describe(seen),second_novel=describe([x for x in pp if x['kind']=='novel' and x['slot']==2]),
            all_novel=describe(pool,UMETRICS),
            teacher_all_text=describe([x for x in pp if x['lex']],('pmax','margin','entropy','top16_mass')))
    return out

def draws_for(req,draws):
    scenes=sorted({x['scene'] for x in req})
    rng=np.random.default_rng(20261209)
    b=rng.multinomial(len(scenes),np.full(len(scenes),1/len(scenes)),size=draws)
    return {s:i for i,s in enumerate(scenes)},np.vstack([np.ones(len(scenes)),b])

def ci(b):
    ok=np.isfinite(b[1:])
    x=b[1:][ok]
    need(np.isfinite(b[0]),'empty observed group')
    return {'estimate':float(b[0]),'ci95':np.quantile(x,[.025,.975]).tolist() if len(x) else None,'valid_draws':int(ok.sum())}

def div(a,b,default=np.nan):
    return np.divide(a,b,out=np.full_like(a,default,dtype=float),where=b!=0)

def compare(rows,boot,metrics,tasks=NATURAL):
    # Equal weight per input language and task. A ratio of counts within a cell.
    ix,w=boot
    counts=np.zeros((len(ix),len(tasks),2,2,len(metrics)+1))
    for x in rows:
        if x['scenario'] not in tasks:continue
        counts[ix[x['scene']],tasks.index(x['scenario']),LANG.index(x['input_lang']),LANG.index(x['lang'])]+=np.array(
            [1]+[x[k] for k in metrics])
    z=(w@counts.reshape(len(ix),-1)).reshape((len(w),)+counts.shape[1:])
    rates=div(z[...,1:],z[...,:1])
    ans=rates.mean(axis=(1,2))
    question=rates.mean(axis=(1,3))
    interaction=(rates[:,:,1,1]-rates[:,:,1,0]-rates[:,:,0,1]+rates[:,:,0,0]).mean(axis=1)
    return {k:dict(zh=ci(ans[:,0,j]),en=ci(ans[:,1,j]),
                   output_gap=ci(ans[:,1,j]-ans[:,0,j]),
                   prompt_gap=ci(question[:,1,j]-question[:,0,j]),
                   interaction=ci(interaction[:,j])) for j,k in enumerate(metrics)}

def confidence_bin(row,method):
    if method=='pmax':return bisect_right(CONF,row['pmax'])
    if method=='margin':return bisect_right([.25,.5,1,2,4],row['margin'])
    if method=='entropy':return bisect_right([.25,.75,1.5,2.5,4],row['entropy'])
    if method=='fine':return min(19,int(row['pmax']*20))
    if method=='joint':
        return (bisect_right([.3,.6,.9],row['pmax']),bisect_right([.5,1.5,3.],row['entropy']),
                bisect_right([.5,1.5],row['margin']))
    raise ValueError(method)

def standardize(rows,boot,method,metric='hit',tasks=NATURAL):
    # Common-support Kitagawa decomposition per task and input language. Recompute
    # support in each bootstrap draw and report support mass without extrapolation.
    ix,w=boot
    pieces=[]
    details={}
    for task,q in product(tasks,LANG):
        part=[r for r in rows if r['scenario']==task and r['input_lang']==q]
        bins=sorted(set(confidence_bin(r,method) for r in part))
        a=np.zeros((len(ix),2,len(bins),2))
        for r in part:
            a[ix[r['scene']],LANG.index(r['lang']),bins.index(confidence_bin(r,method))]+=[1,r[metric]]
        z=(w@a.reshape(len(ix),-1)).reshape(len(w),2,len(bins),2)
        count,num=z[...,0],z[...,1]
        active=(count.min(axis=1,keepdims=True)>0)
        support=div((count*active).sum(-1),count.sum(-1))
        raw=div(num.sum(-1),count.sum(-1))
        rate=div(num,count,0)
        den=(count*active).sum(-1,keepdims=True)
        weight=div(count*active,den)
        pooled=weight.mean(axis=1,keepdims=True)
        balanced=(pooled*rate).sum(-1)
        supported=(weight*rate).sum(-1)
        def delta(m):return m[:,1]-m[:,0]
        residual=delta(balanced)
        mix=delta(supported)-residual
        rest=delta(raw)-delta(supported)
        pieces.append(np.column_stack([delta(raw),balanced[:,0],balanced[:,1],residual,mix,rest,support[:,0],support[:,1]]))
        details[task+'/'+q]=dict(bins=bins,counts=count[0].tolist(),numerators=num[0].tolist(),
            gap=delta(raw)[0],adjusted=residual[0],support=support[0].tolist())
    out=np.mean(pieces,axis=0)
    need(abs(out[0,0]-sum(out[0,3:6]))<1e-9,'standardization accounting')
    return dict({k:ci(out[:,i]) for i,k in enumerate(('raw','zh_equal','en_equal','residual','composition',
                                                        'unsupported','support_zh','support_en'))},cells=details)

def summarize(req,positions,draws,uniform):
    boot=draws_for(req,draws)
    nat=[x for x in positions if x['scenario'] in NATURAL]
    primary=[x for x in nat if x['slot']==1 and x['kind']=='novel']
    result={'cells':cells(req,positions),'subgroups':{},'paired':{},'adjusted':{}}
    for scope,subset in [
       ('primary',primary),('all_first',[x for x in nat if x['slot']==1]),
       ('first_text',[x for x in nat if x['slot']==1 and x['lex']]),
       ('new_in_reply',[x for x in nat if x['slot']==1 and x['lex'] and not x['in_reply']]),
       ('text_confident',[x for x in nat if x['slot']==1 and x['lex'] and x['pmax']>=.9]),
       ('observed_seen',[x for x in nat if x['slot']==1 and x['kind']=='seen']),
       ('second_novel',[x for x in nat if x['slot']==2 and x['kind']=='novel']),
       ('all_slots_novel',[x for x in nat if x['slot']<=7 and x['kind']=='novel']),
       ('confident',[x for x in primary if x['pmax']>=.9]),
       ('very_confident',[x for x in primary if x['pmax']>=.99]),
       ('uncertain',[x for x in primary if x['pmax']<.5]),
       ('first64',[x for x in primary if x['j']<64]),
       ('no_tie',[x for x in primary if x['margin']>0]),
       ('matched_language',[x for x in primary if x['language_ok']]),
       ('copy',[x for x in positions if x['slot']==1 and x['scenario']=='copy'])]:
        result['subgroups'][scope]={l:describe([x for x in subset if x['lang']==l]) for l in LANG}
        tasks=('copy',) if scope=='copy' else NATURAL
        if len({(x['scenario'],x['input_lang'],x['lang']) for x in subset})==len(tasks)*4:
            result['paired'][scope]=compare(subset,boot,METRICS,tasks)
    for task in NATURAL:
        one=[x for x in primary if x['scenario']==task]
        result['paired'][task]=compare(one,boot,METRICS,(task,))
        result['adjusted'][task]=standardize(one,boot,'pmax',tasks=(task,))
    for name,subset in [('first_text',[x for x in nat if x['slot']==1 and x['lex']]),
                        ('new_in_reply',[x for x in nat if x['slot']==1 and x['lex'] and not x['in_reply']]),
                        ('all_first',[x for x in nat if x['slot']==1]),
                        ('first64',[x for x in primary if x['j']<64]),
                        ('all_slots_novel',[x for x in nat if x['slot']<=7 and x['kind']=='novel'])]:
        result['adjusted'][name]=standardize(subset,boot,'pmax')
    for name in ['pmax','margin','entropy','fine','joint']:
        result['adjusted'][name]=standardize(primary,boot,name)
    for metric in ['outside','inside','overlap','kl','selector_overlap','first_raw','regret']:
        result['adjusted'][metric]=standardize(primary,boot,'pmax',metric)
    for task in ['rewrite','free','natural']:
        subset=[x for x in primary if task=='natural' or x['scenario']==task]
        result['subgroups']['confidence_'+task]={str(i):{l:describe([x for x in subset
            if x['lang']==l and confidence_bin(x,'pmax')==i]) for l in LANG} for i in range(6)}
    if uniform:
        allp=[x for x in nat if x['kind']=='novel' and 'uniform_hit' in x]
        result['paired']['uniform']=compare(allp,boot,UMETRICS)
        result['adjusted']['uniform']=standardize(allp,boot,'pmax','uniform_hit')
    return result
