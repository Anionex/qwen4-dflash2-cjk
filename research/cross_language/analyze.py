"""Local-only analysis of the matched experiments. No inference or checkpoint selection."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
import records as R
import statistics_cross as S
from common import atomic_json

LANG=R.LANG

def matched(rows,boot):
    """Exploratory same-scene matching. Outcomes never enter pairing or distance."""
    groups=defaultdict(lambda:defaultdict(list))
    for x in rows:
        if x['scenario'] in R.NATURAL and x['slot']==1 and x['kind']=='novel':
            groups[x['scene'],x['scenario'],x['input_lang']][x['lang']].append(x)
    pool=[]
    counts=defaultdict(int)
    for key,g in sorted(groups.items()):
        z,e=g['zh'],g['en']
        for l in LANG:counts[l]+=len(g[l])
        candidates=[]
        for i,a in enumerate(z):
            for j,b in enumerate(e):
                d=[abs(a[k]-b[k])/bound for k,bound in [('pmax',.025),('entropy',.20),('margin',.4)]]
                if max(d)<=1:candidates.append((sum(v*v for v in d),i,j))
        usedz=set();usede=set()
        for _,i,j in sorted(candidates):
            if i not in usedz and j not in usede:
                pool.extend([z[i],e[j]])
                usedz.add(i);usede.add(j)
    return dict(pairs=len(pool)//2,eligible=dict(counts),
                support={l:len(pool)/2/counts[l] for l in LANG},
                metrics=S.compare(pool,boot,S.METRICS),
                cells={k:{l:S.describe([x for x in pool if x['scenario']==k and x['lang']==l]) for l in LANG}
                       for k in R.NATURAL})

def repeat_agreement(first,repeat):
    """Measure only where the two runs have the same prompt AND full generated prefix."""
    agg=defaultdict(lambda:defaultdict(int))
    for ident,(b,brows) in repeat.items():
        a,arows=first[ident]
        l=ident.split('-')[-1]
        t=agg[l]
        t['requests']+=1
        t['identical_output']+=int(a==b)
        t['prefill_match']+=int(a[0]==b[0])
        if a[0]!=b[0]:continue
        for x,y in zip(arows,brows):
            t['shared_prefix']+=1
            agree=x['target']==y['target']
            t['agree']+=int(agree)
            if x['pmax']>=.9:
                t['confident']+=1;t['confident_agree']+=int(agree)
            if x['pmax']<.5:
                t['uncertain']+=1;t['uncertain_agree']+=int(agree)
            if x['slot']==1 and x['kind']=='novel':
                t['novel']+=1;t['novel_agree']+=int(agree)
                if min(x['pmax'],y['pmax'])>=.9 and agree:
                    t['twice_confident_first']+=1
                    t['twice_confident_hit']+=int(x['hit'])
                    t['twice_confident_covered']+=int(x['covered'])
            if not agree:break
    return {k:dict(v) for k,v in agg.items()}

def illustrations(answers,vocab):
    groups=defaultdict(list)
    for ident,(ids,rows) in answers.items():
        for x in rows:
            if x['scenario']=='free' and x['slot']==1 and x['kind']=='novel' and x['pmax']>=.99 and not x['covered']:
                groups[x['lang']].append((x['draft_rank'],ident,x['j'],x))
    out={}
    for l,group in groups.items():
        rank,ident,j,x=sorted(group)[len(group)//2]
        text=lambda tokens:b''.join(vocab.get(k,b'') for k in tokens).decode('utf8','replace')
        out[l]=dict(n=len(group),id=ident,offset=j,prefix=text(answers[ident][0][:j])[-70:],
                    gold=text([x['target']]),draft=text([x['proposed']]),rank=rank,rank_end=x['rank_end'],
                    pmax=x['pmax'],target_p_chosen=x['target_p_chosen'],draft_p_target=x['draft_p_target'])
    return out

def rates_cr(req,boot):
    ix,w=boot
    result={}
    for task in ['copy','rewrite','free','natural']:
        tasks=(task,) if task!='natural' else R.NATURAL
        if task=='copy' and not any(r['scenario']=='copy' for r in req):
            continue  # Only the two natural tasks were prespecified for repetition.
        counts=np.zeros((len(ix),len(tasks),2,2,6))
        for r in req:
            if r['scenario'] not in tasks:continue
            counts[ix[r['scene']],tasks.index(r['scenario']),LANG.index(r['input_lang']),LANG.index(r['lang'])]+=np.array(
                [r[k] for k in ['tokens','rounds','correct','proposed','first','two']])
        z=(w@counts.reshape(len(ix),-1)).reshape((len(w),)+counts.shape[1:])
        result[task]={}
        for k,x,y in [('al',0,1),('acceptance',2,3),('first',4,1),('two',5,1)]:
            rate=z[...,x]/z[...,y]
            out=rate.mean(axis=(1,2))
            inp=rate.mean(axis=(1,3))
            result[task][k]=dict(zh=S.ci(out[:,0]),en=S.ci(out[:,1]),gap=S.ci(out[:,1]-out[:,0]),
                                 prompt_gap=S.ci(inp[:,1]-inp[:,0]))
    return result

def analyze(root,label,vocab,n,uniform):
    req,pos,ans,ck,summary=R.read_bank(root,label,vocab,uniform)
    current=S.summarize(req,pos,n,uniform)
    boot=S.draws_for(req,n)
    current['aggregate']=rates_cr(req,boot)
    current['same_scene']=matched(pos,boot)
    current['n']=summary
    current['checks']=ck
    current['language_mismatches']=[r['id'] for r in req if not r['language_ok']]
    current['copy_mismatches']=[r['id'] for r in req if r['exact_copy'] is False]
    bad={r['scene'] for r in req if not r['language_ok']}
    clean=[x for x in pos if x['scene'] not in bad and x['scenario'] in R.NATURAL and x['slot']==1 and x['kind']=='novel']
    clean_boot=S.draws_for([r for r in req if r['scene'] not in bad],n)
    current['complete_scenes']=dict(excluded=sorted(bad),metrics=S.compare(clean,clean_boot,S.METRICS),
                                     adjusted=S.standardize(clean,clean_boot,'pmax'))
    if uniform:
        current['selector_ranks']=selector_ranks(root/label,pos)
    current['examples']=illustrations(ans,vocab)
    current['all_ids']=sorted(r['id'] for r in req)
    current['hashes']={k:R.sha(root/label/k) for k in ['summary.json','recipe.json','resolved.json']+(['uniform.json'] if uniform else [])}
    return current,ans,req,pos

def selector_ranks(folder,pos):
    j=R.load(folder/'ranks.json')
    R.need(j['sha256']==R.sha(R.HERE/'selector_order.py') and j['rows_sha256']==R.digest(j['rows'])
           and j['recipe']==R.load(folder/'summary.json')['recipe'],'order provenance')
    lookup={r['id']:iter(r['values']) for r in j['rows']}
    counts=defaultdict(lambda:defaultdict(int))
    aligned={l:[] for l in LANG}
    for x in pos:
        if x['slot']!=1 or 'uniform_hit' not in x:continue
        before,after,u,a=next(lookup[x['id']])
        R.need(bool(before)==bool(after)==x['covered'],'coverage disagreement')
        c=counts[x['lang']]
        c['n']+=1;c['different_selected_token']+=int(a!=x['proposed'])
        c['different_hit']+=int((a==x['target'])!=x['hit'])
        c['different_unary_token']+=int(u!=x['draft_top'])
        if x['scenario']!='copy' and x['kind']=='novel' and before:
            aligned[x['lang']].append([before,after])
    R.need(all(next(rows,None) is None for rows in lookup.values()),'unmatched ranks')
    report={}
    for l,a in aligned.items():
        z=np.array(a)
        report[l]=dict(n=len(z),mean=z.mean(axis=0).tolist(),median=np.median(z,axis=0).tolist(),
                      moved_up=int((z[:,1]<z[:,0]).sum()),moved_down=int((z[:,1]>z[:,0]).sum()),
                      stayed=int((z[:,1]==z[:,0]).sum()),checks=dict(counts[l]))
    return dict(report,file_sha256=R.sha(folder/'ranks.json'))

def run(root,draws,uniform,repeat):
    vocab=R.vocabulary()
    main,ans,req,pos=analyze(root,'main01',vocab,draws,uniform)
    output={'main':main,'draws':draws,'seed':20261209,
            'analysis_sha256':{k.name:R.sha(k) for k in sorted(R.HERE.glob('*.py'))}}
    if repeat:
        rep,b,_,_=analyze(root,'repeat01',vocab,draws,uniform)
        output['repeat']=rep
        output['agreement']=repeat_agreement(ans,b)
        comparable=[x for x in pos if x['id'] in b and x['slot']==1 and x['kind']=='novel']
        comparable_req=[r for r in req if r['id'] in b]
        boot=S.draws_for(comparable_req,draws)
        output['original_repeat_subset']=dict(primary=S.compare(comparable,boot,S.METRICS),
                                              adjusted=S.standardize(comparable,boot,'pmax'))
    return output

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('--interim',action='store_true',help='Main bank only, before offline replay')
    p.add_argument('--draws',type=int,default=5000)
    args=p.parse_args()
    if not 100<=args.draws<=20000:p.error('draws must be 100–20000')
    out=run(args.root,args.draws,not args.interim,not args.interim)
    path=args.root/('interim.json' if args.interim else 'results.json')
    atomic_json(path,out)
    print(path,R.sha(path),flush=True)
    for name in ['main','repeat']:
        if name in out:
            m=out[name]
            print(name,m['n']['rows'],m['checks'],m['adjusted']['pmax']['raw'],m['adjusted']['pmax']['residual'])
