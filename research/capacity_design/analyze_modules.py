"""Per-answer Shapley decomposition of the four groups of trained tensors."""
from itertools import permutations
from pathlib import Path
import argparse
import numpy as np
from analyze_factor import D,digest,expand,comparison
from analyze_micro import DEST,HERE,read,write,sha


def split_contributions(values):
    """Average marginal differences over all orders. Last two axes may contain anything."""
    if len(values)!=16:
        raise ValueError('all sixteen subsets required')
    changes=np.zeros((4,*values.shape[1:]),dtype='f8')
    for order in permutations(range(4)):
        mask=0
        for j in order:
            k=mask|(1<<j)
            changes[j]+=values[k]-values[mask]
            mask=k
    changes/=24
    assert np.allclose(changes.sum(0),values[15]-values[0],rtol=0,atol=1.e-8)
    return changes


def load(home,spec,phase):
    src=D/spec['tag']
    plan=read(src/'protocol.json')
    assert digest(plan)==spec['training']
    assert digest(read(src/'schedule.json'))==plan['schedule']['sha256']
    assert spec['writer']==sha(HERE/'module_mix.py') and sum(spec['sizes'])==395158784
    assert sorted(set(spec['groups'].values()))==list(range(4)) and len(spec['groups'])==81
    rows=[]
    for k in range(16):
        v=read(home/f'{k:02}-{phase}.json')
        assert v['driver']==sha(HERE/'factor_eval.py') and v['protocol']==digest(spec)
        assert v['cohort']==phase and v['mask']==k and v['independent_walk']
        assert digest(v['rows'])==v['sha256']
        keys=[r['id'] for r in v['rows']]
        assert digest(keys)==v['ids']==spec['dev' if phase=='dev' else 'fit']
        assert len(set(keys))==len(keys)==(100 if phase=='dev' else 32)
        if k in (0,15):
            name='base' if k==0 else 'B-'+str(spec['step'])
            ref=read(src/'evaluation'/f'{name}-{phase}.json')
            assert ref['sha256']==digest(ref['rows']) and ref['protocol']==spec['training']
            assert ref['checkpoint']==spec['base' if k==0 else 'model']
            assert ref['rows']==v['rows']
        for j,r in enumerate(v['rows']):
            expand(r)
            if k:
                assert all(r[f]==rows[0]['rows'][j][f] for f in ('id','response','lang','offsets','focus','bucket'))
                assert r['counts']['tokens']==rows[0]['rows'][j]['counts']['tokens']
                # The selector must leave the full-vocabulary model unchanged.
                if k>=8:
                    orig=rows[k-8]['rows'][j]
                    assert all(r['counts'][f]==orig['counts'][f] for f in ('kl','raw','coverage'))
                    assert all(r['masks'][t:t+4]==orig['masks'][t:t+4] for t in range(2,len(r['masks']),6))
        rows.append(v)
    return rows


def summarize(records,names,predicate):
    selected=[[r['counts'] for r in x['rows'] if predicate(r)] for x in records]
    n=len(selected[0])
    keys=['checks','raw','coverage','hit','hit2','accepted','kl']
    sign=np.array([-1,1,1,1,1,1,-1])
    matrix=np.array([[[r[k] for k in keys] for r in rs] for rs in selected])*sign
    effects=split_contributions(matrix)
    root=np.array([[r['checks'],r['fixed'],r['two'],r['tokens']] for r in selected[0]])
    draws=np.random.default_rng(2026120918).multinomial(n,np.full(n,1/n),size=5000)
    weights=np.vstack([np.ones(n,dtype=int),draws])
    calls,fixed,two,tokens=(weights@root).T
    denom=np.stack([calls/100,fixed/100,fixed/100,fixed/100,two/100,fixed,fixed],1)
    def ci(a):return [float(a[0]),*np.quantile(a[1:],[.025,.975]).tolist()]
    def fold(x):
        metrics=(weights@x)/denom
        lbl=['fewer_checks_pct','raw_pp','coverage_pp','first_pp','two_pp','accepted_per_anchor','kl_reduction']
        return dict(saved=float(x[:,0].sum()),**{key:ci(v) for key,v in zip(lbl,metrics.T,strict=True)})
    pieces={}
    for j,name in enumerate(names):
        bit=1<<j
        pieces[name]=dict(mean=fold(effects[j]),alone=fold(matrix[bit]-matrix[0]),
                           last=fold(matrix[15]-matrix[15-bit]))
    table=[]
    for k,m in enumerate(matrix):
        new=weights@(-m[:,0])
        table.append(dict(mask=k,calls=int(new[0]),al=float(tokens[0]/new[0]),
                          AL_pct=ci(100*(calls/new-1)),first_pct=float(100*m[:,3].sum()/fixed[0])))
    return dict(rows=n,calls=int(calls[0]),fixed=int(fixed[0]),tokens=int(tokens[0]),cells=table,
                total=fold(matrix[15]-matrix[0]),attribution=pieces,
                without_selector=comparison(records[15],records[7],predicate)[0],
                paired_checks=np.asarray(-matrix[:,:,0],dtype=int).T.tolist())


def main():
    p=argparse.ArgumentParser()
    p.add_argument('tag',nargs='?',default='module-mix01')
    a=p.parse_args()
    home=D.parent/a.tag
    spec=read(home/'protocol.json')
    output={}
    for phase in ('dev','training'):
        records=load(home,spec,phase)
        by={'actual_zh':lambda r:r['response']=='zh','all':lambda r:True}
        if phase=='dev':
            for lang in ('zh','ja','ko','en','code'):
                by['prompt_'+lang]=lambda r,l=lang:r['lang']==l
        result={k:summarize(records,spec['names'],f) for k,f in by.items()}
        output[phase]=dict(groups=result,hashes=[x['sha256'] for x in records],
                           ordered_ids=[r['id'] for r in records[0]['rows']])
        v=result['actual_zh']
        print(phase,'AL percent',np.round(v['cells'][15]['AL_pct'],3),'saved',v['total']['saved'])
        for name,part in v['attribution'].items():
            print(name,'saved (mean, alone, last)',np.round([part[k]['saved'] for k in ('mean','alone','last')],2),
                  'fewer checks %',np.round(part['mean']['fewer_checks_pct'],3))
    write(DEST/(a.tag+'.json'),dict(protocol=spec,reducer=sha(Path(__file__)),results=output,
          orderings=24,draws=5000,estimand='Contributions of parameter substitutions to replay checks. '
          'Training-time interactions cannot be identified by swapping frozen parameter groups.'))


if __name__=='__main__':main()
