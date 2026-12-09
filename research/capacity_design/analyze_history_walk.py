"""Audit complete prefix decisions. No latency inference from this intervention."""
from pathlib import Path
import numpy as np
from analyze_factor import D,comparison,digest
from analyze_micro import HERE,DEST,sha,read,write
from compare_coverage import arm


def main():
    path=D.parent/'history-walk01'
    fit=D.parent/'history-coeff01/fit.json'
    proof=read(fit)
    assert proof['fit']==sha(D.parent/'history-layers01/fit.json')
    assert proof['decisions']==sha(D.parent/'history-layers01/discrete.json')
    assert proof['max_error']==0 and proof['writer']==sha(HERE/'history_coefficients.py')
    assert proof['receipt']==sha(D.parent/'history-bank01/receipt.json')
    spec,_,get=arm('coverage6400-03')
    before={'base':read(D/'coverage6400-03/evaluation/base-dev.json'),'B-4800':get(4800,'dev')[0]}
    groups={'actual_zh':lambda r:r['response']=='zh','all':lambda r:True}
    for lang in ('zh','ja','ko','en','code'):
        groups['prompt_'+lang]=lambda r,l=lang:r['lang']==l
    records={}
    after={}
    for tag,initial in before.items():
        obj=read(path/(tag+'.json'))
        assert obj['reference']==initial['sha256']==digest(initial['rows'])
        assert obj['ids']==initial['ids'] and obj['checkpoint']==initial['checkpoint']
        assert initial['protocol']==digest(spec)
        assert obj['fit']==sha(fit) and obj['intervention']==sha(HERE/'history_walk.py')
        assert obj['driver']==initial['driver']==sha(HERE/'factor_eval.py')
        assert obj['sha256']==digest(obj['rows']) and obj['changed_slots']==[1]
        assert obj['diagnostic_only'] and obj['no_future'] and obj['alpha']==.25
        assert obj['independent_walk'] and obj['cohort']=='dev'
        for r,s in zip(initial['rows'],obj['rows'],strict=True):
            x,y=[np.frombuffer(bytes.fromhex(v['masks']),dtype='u1').reshape(-1,3) for v in (r,s)]
            # Unmodified later unary slots must match, even after a first-token change.
            assert (((x[:,1:]^y[:,1:])&254)==0).all()
            assert (((x[:,0]^y[:,0])&254)[((x[:,0]&y[:,0])&1)>0]==0).all()
        after[tag]=obj
        records[tag]=dict(source=initial['sha256'],intervention=obj['sha256'],file=sha(path/(tag+'.json')))
    out={}
    for k,x,y in [('initial',before['base'],after['base']),('trained',before['B-4800'],after['B-4800']),
                  ('combined_vs_initial',before['base'],after['B-4800'])]:
        out[k]={g:comparison(x,y,v)[0] for g,v in groups.items()}
        for g,z in out[k].items():
            c=z['counts']
            print(k,g,c['ref_calls'],c['calls'],np.round(z['al_percent'],3),c['gains'],c['losses'],
                  'top16',c['coverage_diff'],'kl',round(z['kl_change'],5))
    write(DEST/'history-walk.json',dict(diagnostic_only=True,driver=sha(Path(__file__)),
           pairing=sha(HERE/'analyze_factor.py'),records=records,fit=proof,draws=5000,results=out))


if __name__=='__main__':main()
