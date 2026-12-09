"""Recount opportunities and walks from sealed-independent validation bitmaps."""
from collections import Counter
from pathlib import Path
import hashlib, json, sys
import numpy as np
from analyze_micro import ROOT,HERE,DEST,sha,read,write
sys.path.insert(0,str(ROOT/'scripts'))
from validation_prefix import evaluate_trace,digest

D=ROOT/'.run/analysis/capacity-v1/c/factor'
def expand(row):
    n=row['counts']['tokens']
    table=np.frombuffer(bytes.fromhex(row['masks']),dtype='u1').reshape(n-1,3)
    loc=np.array(row['offsets'])
    assert np.all(loc[1:]>loc[:-1]) and loc[0]==0 and loc[-1]<n-1
    ix=table[loc]
    assert ix.tobytes().hex()==row['fixed']
    c=row['counts']
    f=np.unpackbits(np.frombuffer(bytes.fromhex(row['focus']),dtype='u1'))[:len(ix)].astype(bool)
    hit=(ix[:,0]&1).astype(bool)
    cov=(ix[:,2]&1).astype(bool)
    a=np.stack([(ix[:,0]&((1<<k)-1))==(1<<k)-1 for k in range(1,8)],1).sum(1)
    assert (c['hit'],c['coverage'],c['hit2'],c['accepted'])==(hit.sum(),cov.sum(),(a>=2).sum(),a.sum())
    assert (c['focus'],c['f_hit'],c['f_coverage'])==(f.sum(),hit[f].sum(),cov[f].sum())
    v=evaluate_trace(dict(row,tokens=n,prompt_tokens=1),n)
    assert v['verifies']==c['checks']
    return dict(h=hit,f=f,c=cov,accepted=a,offsets=loc,n=n,calls=c['checks'],matches2=(a>=2))

def comparison(base,cand,group):
    nums=[]
    aggregate=Counter()
    tags=[]
    for old,new in zip(base['rows'],cand['rows'],strict=True):
        assert all(old[k]==new[k] for k in ('id','response','lang','offsets','focus','scenario','bucket'))
        if not group(old):continue
        a=expand(old)
        b=expand(new)
        assert a['n']==b['n']
        f=a['f']
        assert np.array_equal(f,b['f'])
        h=a['h']
        y=b['h']
        c=old['counts']
        d=new['counts']
        gain=~h&y
        loss=h&~y
        plus=b['accepted']-a['accepted']
        one=dict(rows=1,anchors=len(h),tokens=a['n'],ref_calls=a['calls'],calls=b['calls'],
             gains=int(gain.sum()),losses=int(loss.sum()),focus=int(f.sum()),
             focus_gains=int(gain[f].sum()),focus_losses=int(loss[f].sum()),
             other_gains=int(gain[~f].sum()),other_losses=int(loss[~f].sum()),
             hit2_diff=d['hit2']-c['hit2'],fixed_accept_diff=int(plus.sum()),
             fixed_first_diff=int(y.sum())-int(h.sum()),
             fixed_later_diff=int(plus.sum())-int(y.sum())+int(h.sum()),
             kl_diff=d['kl']-c['kl'],coverage_diff=d['coverage']-c['coverage'],
             focus_coverage_diff=d['f_coverage']-c['f_coverage'])
        aggregate.update(one)
        nums.append((a['calls'],b['calls'],len(h),int(gain.sum())-int(loss.sum()),int(f.sum()),
                     d['f_coverage']-c['f_coverage'],d['f_hit']-c['f_hit']))
        tags.append([old['id'],*nums[-1]])
    v=np.array(nums)
    draws=np.random.default_rng(2026120913).multinomial(len(v),np.full(len(v),1/len(v)),size=5000)
    vals=np.vstack([v.sum(0),draws@v])
    def ratio(i,j,base=0):
        x=vals[:,j]>0
        rates=100*(vals[x,i]/vals[x,j]-base)
        return None if not len(rates) else [float(rates[0]),*np.quantile(rates[1:],[.025,.975]).tolist()]
    return dict(counts=aggregate,al_percent=ratio(0,1,1),first_pp=ratio(3,2),
                focus_coverage_pp=ratio(5,4),focus_hit_pp=ratio(6,4),
                kl_change=aggregate['kl_diff']/aggregate['anchors'],
                row_diff_sha256=digest(tags)),tags

def analyze(tag):
    path=D/tag
    if not path.exists():
        path=ROOT/'.run/analysis/capacity-v1/a/factor'/tag
    spec=read(path/'protocol.json')
    schedule=read(path/'schedule.json')
    assert spec['schedule']['sha256']==digest(schedule)
    base=read(path/'evaluation/base-dev.json')
    assert base['sha256']==digest(base['rows']) and len(base['rows'])==spec['bank_receipt']['valid']['rows']
    assert base['protocol']==digest(spec) and base['driver']==sha(HERE/'factor_eval.py')
    assert set(row['id'] for row in base['rows']).isdisjoint(v['id'] for u in schedule for v in u)
    groups={'actual_zh':lambda r:r['response']=='zh','question_zh':lambda r:r['lang']=='zh',
            'other':lambda r:r['lang']!='zh','all':lambda r:True}
    results={}
    paired={}
    for arm in spec['arms']:
        if tag=='paired600-s719' and arm in ('C','D'):continue
        final=read(path/arm/'final.json')
        assert final['identity']==digest(spec) and final['log']==sha(path/arm/'progress.jsonl')
        for chk in final['checkpoints']:
            label=f"{arm}-{chk['step']}"
            v=read(path/'evaluation'/(label+'-dev.json'))
            assert v['checkpoint']==chk['sha256'] and v['driver']==base['driver']
            assert v['protocol']==digest(spec) and v['sha256']==digest(v['rows'])
            assert v['ids']==base['ids'] and v['independent_walk']
            scores={}
            for name,filter_fn in groups.items():
                scores[name],raw=comparison(base,v,filter_fn)
                if name=='all':paired[label]=raw
            results[label]=dict(summary=v['summary'],changes=scores,weights=chk['sha256'],stats=chk,
                   row_digest=v['sha256'],log=final['log'])
            q=scores['actual_zh']
            print(tag,label,'AL %',np.round(q['al_percent'],3),'hit',np.round(q['first_pp'],3),
                  'focus',np.round(q['focus_hit_pp'],3),flush=True)
    data=dict(protocol=spec,baseline=base['summary'],baseline_sha256=base['sha256'],
              native_acceptance_mismatch=sum(r['counts']['changed_acceptance'] for r in base['rows']),
              results=results)
    write(DEST/(tag+'.json'),data)
    write(DEST/(tag+'-paired.json'),dict(columns=['id','original_calls','calls','anchors','net_first','focus',
                     'net_focus_coverage','net_focus_first'],values=paired))
    return data

if __name__=='__main__':
    for name in sys.argv[1:] or ['pilot200-01','pilot200-05','pilot200-10']:analyze(name)
