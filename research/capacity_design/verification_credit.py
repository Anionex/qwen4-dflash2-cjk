"""Account for every saved verification on the fixed greedy validation continuations."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from analyze_micro import DEST,HERE,read,sha,write
from analyze_factor import D,digest
from analyze_opportunity import HOME
from complement import prefix_lengths
from compare_coverage import arm


def suffix(lengths):
    n=len(lengths)
    value=[0]*(n+8)
    for i in reversed(range(n)):
        step=int(lengths[i])
        if not 0<=step<=min(7,n-i):
            raise ValueError('invalid accepted prefix')
        value[i]=1+value[i+1+step]
    return value


def changes(left,right):
    """Keep the old continuation cost as potential and follow the *new* walk.

    For every new edge i -> j, charge V_old(i)-1-V_old(j). Summing this
    telescopes to the difference in total calls even when paths never rejoin.
    """
    if len(left)!=len(right):
        raise ValueError('different answer lengths')
    v=suffix(left)
    u=suffix(right)
    pos=total=0
    while pos<len(left):
        j=pos+1+int(right[pos])
        credit=v[pos]-1-v[j]
        total+=credit
        if left[pos]!=right[pos]:
            yield pos,int(left[pos]),int(right[pos]),credit
        else:
            assert credit==0
        pos=j
    assert total==v[0]-u[0]


def inputs():
    d=read(HOME/'summary.json')
    assert d['script']==sha(HERE/'opportunity.py') and d['split']=='validation'
    assert d['decisions']==sha(HOME/'decisions.npz')
    arr=np.load(HOME/'decisions.npz')['x']
    assert len(arr)==sum(r['n'] for r in d['rows']) and np.isfinite(arr).all()
    parts=np.split(arr,np.cumsum([r['n'] for r in d['rows']])[:-1])
    data={r['id']:(r,x) for r,x in zip(d['rows'],parts,strict=True) if r['response']=='zh'}
    assert len(data)==57
    return d,data


def repair_once(data):
    table=defaultdict(Counter)
    for r,x in data.values():
        hit=x[:,:,0].astype(bool)
        n=r['n']
        base=hit.cumprod(1).sum(1)
        v=suffix(base)
        assert v[0]==r['checks']
        i=0
        while i<n:
            j=int(base[i])
            if j<7 and i+j<n:
                # Scores use the true preceding token. Continue after this one correction.
                new=j+1+int(hit[i,j+1:].cumprod().sum())
                gain=v[i+1+j]-v[i+1+new]
                for k in ('all','slot_'+str(j+1),'admitted' if x[i,j,1] else 'missing'):
                    table[k][gain]+=1
            i+=j+1
    return table


def estimate(data,baseline,candidate,reverse=False):
    side=1 if not reverse else -1
    by_group=defaultdict(Counter)
    details=[]
    for k,(r,t) in data.items():
        a,b=baseline[k],candidate[k]
        assert all(a[g]==b[g]==r[g] for g in ('id','response','lang','offsets','scenario'))
        assert a['bucket']==b['bucket']=='short'
        assert a['counts']['tokens']==b['counts']['tokens']==r['n']+1
        x,y=prefix_lengths(a),prefix_lengths(b)
        assert np.array_equal(x,t[:,:,0].cumprod(1).sum(1))
        assert suffix(x)[0]==r['checks']==a['counts']['checks'] and suffix(y)[0]==b['counts']['checks']
        masks=[bytes.fromhex(row['masks']) for row in (a,b)]
        entries=[]
        for pos,before,after,raw in changes(*((y,x) if reverse else (x,y))):
            old,new=(after,before) if reverse else (before,after)
            saved=side*raw
            j=min(old,new)
            cov=bool(masks[int(old>new)][3*pos+2]&(1<<j))
            p=t[pos,j,9]
            assert 0<p<=1 and t[pos,j,7]
            keys=['all','longer' if new>old else 'shorter',
                  'slot_'+str(j+1),'ranking' if cov else 'admission',
                  'p90' if p>=.9 else ('p50_90' if p>=.5 else 'p_lt50'),
                  'novel_han' if t[pos,j,5] and t[pos,j,6] else 'other',
                  ('gain_' if new>old else 'loss_')+('ranking' if cov else 'admission')]
            for label in keys:
                by_group[label].update(dict(edges=1,saved=saved,positive=max(0,saved),
                   negative=max(0,-saved),neutral=int(saved==0),fixed_difference=new-old))
            entries.append([pos,old,new,saved])
        want=r['checks']-b['counts']['checks']
        assert sum(z[-1] for z in entries)==want
        details.append([k,r['checks'],b['counts']['checks'],entries])
    assert by_group['all']['saved']==sum(u-v for _,u,v,_ in details)
    return dict(groups=by_group,per_answer=details)


def measure(tag,step,data):
    p,_,get=arm(tag)
    base=read(D/tag/'evaluation/base-dev.json')
    cand,_=get(step,'dev')
    assert base['protocol']==digest(p) and base['sha256']==digest(base['rows'])
    assert base['driver']==cand['driver'] and base['ids']==cand['ids']
    rows=[{r['id']:r for r in obj['rows']} for obj in (base,cand)]
    fwd=estimate(data,*rows)
    rev=estimate(data,*rows,reverse=True)
    a,b=[s['groups'] for s in (fwd,rev)]
    assert a['all']['saved']==b['all']['saved']
    print(tag,step,'saved',a['all']['saved'],'longer/shorter',*[a[j]['saved'] for j in ('longer','shorter')],
          'first/second',*[a[j]['saved'] for j in ('slot_1','slot_2')],
          'rank/entry',*[a[j]['saved'] for j in ('ranking','admission')])
    return dict(tag=tag,step=step,checkpoint=cand['checkpoint'],protocol=digest(p),
                baseline=base['sha256'],candidate=cand['sha256'],new_path=fwd,old_path=rev)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('cases',nargs='+',help='tag@step')
    parser.add_argument('--out',type=Path,default=DEST/'verification-credit.json')
    args=parser.parse_args()
    origin,data=inputs()
    once=repair_once(data)
    print('one repair, signed savings',once['all'])
    results=[]
    for case in args.cases:
        tag,num=case.split('@')
        results.append(measure(tag,int(num),data))
    write(args.out,dict(source=origin['decisions'],driver=sha(Path(__file__)),single_repair=once,
          cohort='57 actual Chinese short validation continuations',
          per_answer=['id','base checks','candidate checks','[offset,base hits,new hits,saved]'],
          comparison=results))
