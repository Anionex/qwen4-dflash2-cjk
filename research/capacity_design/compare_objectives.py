"""Compare losses directly on one matched exposure, not through two intervals vs a base."""
import json,sys,hashlib
from collections import Counter
from pathlib import Path
import numpy as np
from analyze_micro import HERE,ROOT,DEST,read,write,sha
from analyze_factor import expand,digest

def interval(deltas,rng):
    n=len(deltas)
    counts=rng.multinomial(n,np.full(n,1/n),size=20000)
    def stat(x):
        return np.stack([100*(x[...,0]/x[...,1]-1),100*x[...,2]/x[...,3],
                         100*x[...,4]/x[...,3],x[...,5]/x[...,3]],axis=-1)
    samples=stat(counts@deltas)
    point=stat(deltas.sum(0))
    bounds=np.quantile(samples,[.025,.975],axis=0)
    return {k:[float(v),*bounds[:,j].tolist()] for j,(k,v) in enumerate(zip(
        ('relative_al_pct','hit_pp','coverage_pp','mean_kl_delta'),point))}

def compare(home,left,right,phase,*,vary_rate=False):
    pairs=[]
    raw=[]
    for tag,arm,step in [left,right]:
        prefix=home/'factor'/tag
        p=read(prefix/'protocol.json')
        x=read(prefix/'evaluation'/f'{arm}-{step}-{phase}.json')
        assert x['protocol']==digest(p) and x['sha256']==digest(x['rows']) and x['driver']==sha(HERE/'factor_eval.py')
        if pairs:
            assert p['schedule']==pairs[0]['schedule'] and p['bank_receipt']==pairs[0]['bank_receipt']
            assert all(p[k]==pairs[0][k] for k in ('seed','steps','batch'))
            if vary_rate:
                assert p['lr']!=pairs[0]['lr']
                assert all(p[k]==pairs[0][k] for k in ('width','checkpoints','terms','cal','code'))
            else:assert p['lr']==pairs[0]['lr']
        pairs.append(p)
        raw.append(x)
    contrasts={}
    for x,y in zip(*[r['rows'] for r in raw],strict=True):
        assert all(x[k]==y[k] for k in ('id','lang','scenario','response','offsets','focus','bucket'))
        a,b=[expand(r) for r in (x,y)]
        z=x['counts']; w=y['counts']
        assert a['n']==b['n'] and z['fixed']==w['fixed']
        vec=[z['checks'],w['checks'],w['hit']-z['hit'],z['fixed'],w['coverage']-z['coverage'],w['kl']-z['kl']]
        for k in ['all','actual-'+x['response'],'prompt-'+x['lang']]:
            contrasts.setdefault(k,[]).append(vec)
    rng=np.random.default_rng(2026120911)
    return {k:dict(rows=len(q),**interval(np.asarray(q),rng)) for k,q in contrasts.items()}

def exposure(name):
    home=ROOT/'.run/analysis/capacity-v1/c/factor'/name
    p=read(home/'protocol.json')
    plan=read(home/'schedule.json')
    assert p['schedule']['sha256']==digest(plan)
    visited=set()
    supervised=set()
    out={}
    for i,batch in enumerate(plan,1):
        for v in batch:
            used=0
            for a in v['anchors']:
                visited.add((v['id'],a))
                # Every window is contiguous and clipping only occurs at the right edge.
            cut=v['slots']
            last=v['anchors'][-1]
            for end in range(last+1,last+8):
                if sum(min(7,end-a) for a in v['anchors'])==cut:break
            else:raise ValueError('impossible count')
            for a in v['anchors']:
                for j in range(a+1,min(a+7,end)+1):
                    used+=1
                    supervised.add((v['id'],j))
            assert used==cut
        if i in p['checkpoints']:
            out[i]=dict(unique_anchors=len(visited),unique_supervised=len(supervised),
                 distinct_answers=len({k for k,j in visited}),slots=sum(v['slots'] for u in plan[:i] for v in u))
    return out

def main():
    d=ROOT/'.run/analysis/capacity-v1'
    results={}
    for name,n in [('window1200-01',320),('window2400-01',1600)]:
        results[name]=dict(exposure=exposure(name))
        for step in [n//4,n//2,n]:
            result={phase:compare(d/'c',(name,'A',step),(name,'B',step),phase) for phase in ['dev','training']}
            results[name][str(step)]=result
            print(name,step,np.round(result['dev']['actual-zh']['relative_al_pct'],3),
                np.round(result['dev']['all']['relative_al_pct'],3),results[name]['exposure'][step])
    for mode in ['hinge','band','ce']:
        name='repair600-v2-'+mode
        result={phase:compare(d/'a',('paired600-s719','A',256),(name,'B',256),phase) for phase in ['dev','training']}
        print(name,np.round(result['dev']['actual-zh']['relative_al_pct'],3))
        results[name]=result
    write(DEST/'loss-contrasts.json',dict(results=results,replicates=20000,driver=sha(Path(__file__))))
if __name__=='__main__':main()
