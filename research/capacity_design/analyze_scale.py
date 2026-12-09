"""Validate fixed scale edits and measure selection bias by answer-level cross-fitting."""
import argparse
from pathlib import Path
import numpy as np
from analyze_factor import D,digest
from analyze_micro import DEST,HERE,read,write,sha
from complement import prefix_lengths,calls,best_path


def score(x,r):
    n=r['counts']['tokens']
    assert x['tokens']==n and all(x[k]==r[k] for k in ('id','lang','response','bucket'))
    a=np.frombuffer(bytes.fromhex(x['amounts']),dtype='u1').reshape(19,n-1)
    assert (a<=7).all() and (a<=np.arange(n-1,0,-1)).all()
    assert np.array_equal(a[0],prefix_lengths(r))
    checks=[calls(v) for v in a]
    assert checks[0]==r['counts']['checks']
    hits=a[:,r['offsets']]>0
    gains=(hits & ~hits[0]).sum(1)
    losses=(~hits & hits[0]).sum(1)
    return dict(id=x['id'],lang=x['lang'],response=x['response'],tokens=n,
                anchors=hits.shape[1],checks=checks,oracle=best_path(a),
                gains=gains.tolist(),losses=losses.tolist(),hits=hits.sum(1).tolist())


def folds(ids):
    if len(set(ids))!=len(ids) or len(ids)<5:
        raise ValueError('need five or more distinct answers')
    ordered=sorted(ids,key=lambda i:digest(['scale-v1',i]))
    result={k:i%5 for i,k in enumerate(ordered)}
    return np.array([result[k] for k in ids])


def out_of_fold(checks,indices):
    assignment=np.full(len(checks),-1)
    choices=[]
    for fold in range(5):
        held=indices==fold
        # One continuation always has the same length across all scale edits.
        # Minimizing total calls maximizes pooled AL. Tie-break to identity.
        best=int(checks[~held].sum(0).argmin())
        assignment[held]=best
        choices.append(best)
    assert (assignment>=0).all()
    return assignment,choices


def summary(rows):
    n=len(rows)
    v=np.array([r['checks'] for r in rows])
    t=sum(r['tokens'] for r in rows)
    h=sum(r['anchors'] for r in rows)
    opt=int(v.sum(0).argmin())
    o=sum(r['oracle'] for r in rows)
    assert o<=v.sum(0).min()
    checks=np.vstack([v.sum(0),np.random.default_rng(2026120917).multinomial(n,np.full(n,1/n),size=5000)@v])
    gain=100*(checks[:,0,None]/checks-1)
    intervals=np.vstack([gain[0],np.quantile(gain[1:],[.025,.975],axis=0)]).T
    cols={k:np.array([r[k] for r in rows]) for k in ('gains','losses','hits')}
    assert np.array_equal(cols['hits']-cols['hits'][:,[0]],cols['gains']-cols['losses'])
    items=[]
    for j,c in enumerate(checks[0]):
        totals={k:int(x[:,j].sum()) for k,x in cols.items()}
        items.append(dict(calls=int(c),al=float(t/c),al_pct=intervals[j].tolist(),
                          first_pct=100*totals['hits']/h,**totals))
    assigned,choices=out_of_fold(v,folds([r['id'] for r in rows]))
    test=int(v[np.arange(n),assigned].sum())
    return dict(rows=n,tokens=t,anchors=h,edits=items,exploratory_best_index=opt,
                crossfit=dict(selected=choices,checks=test,al=t/test,
                              al_pct=100*(int(checks[0,0])/test-1)),
                oracle=dict(calls=o,al=t/o,al_pct=100*(int(checks[0,0])/o-1)))


def analyze(directory,name):
    d=read(directory/(name+'.json'))
    home=D/'coverage6400-03'
    ref=read(home/'evaluation'/(name+'-dev.json'))
    assert d['model']==ref['checkpoint'] and d['verified_prefixes'] and d['subset']=='validation'
    assert d['writer']==sha(HERE/'selector_scale.py') and d['sha256']==digest(d['rows'])
    assert ref['driver']==sha(HERE/'factor_eval.py') and ref['protocol']==digest(read(home/'protocol.json'))
    assert d['reference']==ref['sha256']==digest(ref['rows']) and ref['cohort']=='dev'
    assert d['variants'][0]==['all',1] and len({tuple(v) for v in d['variants']})==19
    rows=[score(x,r) for x,r in zip(d['rows'],ref['rows'],strict=True)]
    assert len(rows)==len(set(r['id'] for r in rows))==100
    groups={'actual_zh':[r for r in rows if r['response']=='zh'],'all':rows}
    for lang in ('zh','ja','ko','en','code'):
        groups['prompt_'+lang]=[r for r in rows if r['lang']==lang]
    stats={k:summary(rs) for k,rs in groups.items()}
    v=stats['actual_zh']
    j=v['exploratory_best_index']
    print(name,'original',v['edits'][0]['calls'],'best',d['variants'][j],v['edits'][j],
          'held out',v['crossfit'],'upper bound',v['oracle'])
    return dict(model=d['model'],variants=d['variants'],reference=d['reference'],stats=stats,
                input_sha256=d['sha256'],outcomes=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag',nargs='?',default='selector-scale01')
    folder=D.parent/p.parse_args().tag
    doc={k:analyze(folder,k) for k in ('base','B-4800')}
    write(DEST/'selector-scale.json',dict(results=doc,writer=sha(HERE/'selector_scale.py'),
        reducer=sha(Path(__file__)),paths=sha(HERE/'complement.py'),draws=5000,
        estimand='Fixed stream AL. Intervals for individual edits are unadjusted for selection. '
                 'Cross-fit on disjoint answer IDs within each group. The oracle knows all labels.'))
