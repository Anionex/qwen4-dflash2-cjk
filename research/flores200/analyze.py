"""Paired sentence-level estimates from the public, text-free FLORES timing tables."""
import argparse, collections, hashlib, json, sys
from pathlib import Path
import numpy as np
from prepare import EXPECTED,PANELS,ROOT,sha
from measure_panel import MODES,RECEIPT,CUSTOM
from bench import locked_draft

REPS=3
DRAWS=20000
SEED=2026120913
def read_panel(root,panel):
    d=root/panel
    proof=json.loads((d/'measurements.json').read_bytes())
    receipt=(root/'commitment.json').read_bytes()
    assert sha(receipt)==RECEIPT==proof['receipt'] and proof['panel']==panel
    sources=json.loads(receipt)
    spec=sources['panels'][panel]
    table=(d/'trials.jsonl').read_bytes()
    assert sha(table)==proof['table_sha256']
    rows=list(map(json.loads,table.splitlines()))
    assert len(rows)==proof['rows']==len(MODES)*len(PANELS[panel])*100*REPS
    index={}
    for mode,meta in proof['modes'].items():
        v=meta['manifest']
        assert v['mode']==mode and v['prompts_sha256']==spec['sha256'] and v['target']==sources['teacher']
        assert v['split']=='flores200_diagnostic' and v['stopping']=='natural_eos_or_cap'
        assert v['phase']=='greedy' and v['width']==(0 if mode=='ar' else 8)
        assert v['draft_sha256']==(None if mode=='ar' else CUSTOM[mode] if mode in CUSTOM else locked_draft(mode)[1])
    reference=proof['modes']['original']['manifest']
    for mode in MODES:
        v=proof['modes'][mode]['manifest']
        for field in ('hardware','prewarm','schedule_sha256','seed_policy','requests'):
            assert v[field]==reference[field],field
        for k,item in reference['resolved'].items():
            if mode!='ar' or not k.startswith('speculative_'):assert v['resolved'][k]==item,k
    for r in rows:
        m,l,n,t=[r[k] for k in ('mode','lang','sentence','trial')]
        assert m in MODES and l in PANELS[panel] and 1<=n<=100 and 0<=t<REPS
        assert r['id']==f'flores200-{n:04}-{EXPECTED[l]}' and r['prompt_sha256']==spec['per_language'][l]['prompt_hashes'][n-1]
        assert 0<r['output_tokens']<=128 and r['elapsed_ns']>0 and r['input_tokens']>0
        assert (m,l,n,t) not in index
        if m=='ar' or r['output_tokens']==1:assert r['verifies']==r['proposed']==r['accepted']==r['tail']==0
        else:
            assert r['verifies']==sum(r['histogram']) and r['proposed']==7*r['verifies']
            assert r['accepted']==sum(i*y for i,y in enumerate(r['histogram']))
            assert r['output_tokens']==1+r['accepted']+r['verifies']-r['tail'] and 0<=r['tail']<=7
        index[m,l,n,t]=r
    return index,proof

def acceptable(r,strict=True):
    if r['marker']=='open_think':return False
    if not strict and r['lang'].startswith('zh-'):return r['answer']=='zh'
    return r['observed']==r['lang']

def observations(index,m,l,ids):
    return [index[m,l,n,t] for n in ids for t in range(REPS)]

def aligned(index,langs,modes=MODES,strict=True):
    return [n for n in range(1,101) if all(acceptable(index[m,l,n,t],strict)
            for m in modes for l in langs for t in range(REPS))]

def language_summary(index,l):
    data={}
    for mode in MODES:
        rows=observations(index,mode,l,range(1,101))
        different=sum(r['output_sha256']!=index['ar',l,r['sentence'],r['trial']]['output_sha256'] for r in rows)
        data[mode]=dict(n=len(rows),observed=collections.Counter(r['observed'] for r in rows),
            language_only=collections.Counter(r['answer'] for r in rows),
            deviations=sum(not acceptable(r) for r in rows),markers=collections.Counter(r['marker'] for r in rows),
            off_language_ids=sorted(set(r['sentence'] for r in rows if not acceptable(r))),
            changed_outputs_vs_ar=different,repeated_output_changes=sum(len({r['output_sha256']
               for r in observations(index,mode,l,[n])})>1 for n in range(1,101)))
    return data

def estimate(index,langs,ids,draws=DRAWS):
    if not ids:return dict(n=0,ids=[])
    out=dict(n=len(ids),ids=ids,languages={},gaps={},comparisons={})
    rng=np.random.default_rng(SEED)
    # All trial rows, both languages and every model of a sentence travel together.
    freq=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=draws)
    weights=np.concatenate([np.ones((1,len(ids))),freq],axis=0)
    def interval(v):
        lo,hi=np.quantile(v[1:],[.025,.975])
        return [float(v[0]),float(lo),float(hi)]
    def change(a,b):return interval((a/b-1)*100)
    speed={}
    al={}
    multi={}
    for l in langs:
        metrics={}
        for m in MODES:
            rows=observations(index,m,l,ids)
            table=np.array([[r['output_tokens'],r['elapsed_ns']/1e9,r['verifies'],r['accepted'],r['proposed'],
                 r['output_tokens'] if r['verifies'] else 0,r['tail'],r['input_tokens']] for r in rows])
            tot=table.reshape(len(ids),REPS,-1)
            totals=weights@tot.sum(1)
            reps=tot.sum(0)
            times=reps[:,0]/reps[:,1]
            speed[m,l]=totals[:,0]/totals[:,1]
            multi[m,l]=speed[m,l]/speed['ar',l]
            report=dict(requests=len(rows),tokens=int(totals[0,0]),seconds=totals[0,1],
                input_tokens=int(totals[0,7]),tps=interval(speed[m,l]),relative_to_ar=interval(multi[m,l]),
                tps_trials=times.tolist(),tps_sd=float(times.std(ddof=1)),
                eos=sum(r['finish']=='stop' for r in rows))
            if m!='ar':
                assert np.all(totals[:,2]>0)
                al[m,l]=totals[:,5]/totals[:,2]
                report.update(al=interval(al[m,l]),acceptance_pct=interval(100*totals[:,3]/totals[:,4]),
                    community_al=interval(1+totals[:,3]/totals[:,2]),verifies=int(totals[0,2]),
                    accepted=int(totals[0,3]),proposed=int(totals[0,4]),truncated_tail=int(totals[0,6]),
                    al_trials=(reps[:,5]/reps[:,2]).tolist())
            metrics[m]=report
        out['languages'][l]=metrics
        for m in CUSTOM:
            for base in ('original','incoai'):
                out['comparisons'].setdefault(m+'_'+base,{})[l]=dict(
                    relative_tps_pct=change(speed[m,l],speed[base,l]),
                    relative_al_pct=change(al[m,l],al[base,l]))
    if 'en' in langs:
        for l in langs:
            if l=='en':continue
            out['gaps'][l]={m:dict(match_english_pct=change(multi[m,'en'],multi[m,l]),
                 tps_needed_at_same_ar=float((speed['ar',l]*multi[m,'en'])[0]))
                     for m in MODES if m!='ar'}
    return out

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--root',type=Path,default=ROOT/'evidence/flores200')
    a.add_argument('--panels',nargs='+',choices=list(PANELS),default=list(PANELS))
    opt=a.parse_args()
    receipts=[]
    for panel in opt.panels:
        index,proof=read_panel(opt.root,panel)
        receipts.append(proof)
        for k in MODES:
            a,b=[p['modes'][k]['manifest'] for p in (receipts[0],proof)]
            assert all(a[q]==b[q] for q in ('hardware','resolved','draft_sha256','target','prewarm'))
        langs=PANELS[panel]
        full=estimate(index,langs,list(range(1,101)))
        subset=estimate(index,langs,aligned(index,langs))
        diagnostics={l:language_summary(index,l) for l in langs}
        doc=dict(table_sha256=proof['table_sha256'],sentence_draws=DRAWS,seed=SEED,interval='paired percentile 95%',
              analysis=sha(Path(__file__).read_bytes()),all=full,common=subset,diagnostics=diagnostics,
              common_language_only=estimate(index,langs,aligned(index,langs,strict=False)),
              per_language_common={l:estimate(index,[l],aligned(index,[l])) for l in langs})
        p=opt.root/panel/'summary.json'
        p.write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        print(panel,'all',full['n'],'common',subset['n'])
        for lang,models in full['languages'].items():
            print(lang,{m:[round(v['tps'][0],2),round(v.get('al',[0])[0],3),
                               diagnostics[lang][m]['deviations']] for m,v in models.items()})
        if panel=='primary':
            for m,v in full['gaps']['zh-Hans'].items():print(m,'gap',np.round(v['match_english_pct'],2))
            for k,v in full['comparisons'].items():print(k,[(l,np.round(u['relative_tps_pct'],2).tolist()) for l,u in v.items()])
if __name__=='__main__':main()
