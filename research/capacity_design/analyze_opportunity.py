"""Counterfactual checks with a fresh anchor after each accepted run, no timing."""
import numpy as np
from analyze_micro import HERE,ROOT,DEST,sha,read,checked,write

HOME=ROOT/'.run/analysis/capacity-v1/c/opportunity02'
def expected(p,n):
    # p[condition,answer,offset,slot]. A failed proposal still emits one bonus.
    c,r,w,k=p.shape
    cost=np.zeros((w+k+1,c,r))
    for j in range(w-1,-1,-1):
        val=cost[j+k+1]
        for t in range(k-1,-1,-1):
            val=cost[j+t+1]+p[:,:,j,t]*(val-cost[j+t+1])
        cost[j]=(1+val)*(n>j)
    return cost[0]

def analyze(rows,x):
    n=np.array([r['n'] for r in rows])
    m=len(n)
    checks=np.array([r['checks'] for r in rows])
    v=np.zeros((m,n.max(),7,10),dtype=np.float32)
    for a,b in zip(v,x,strict=True):a[:len(b)]=b
    hit,cov,rank,rawrank,gap,han,novel,valid,raw,p=v.transpose(3,0,1,2)
    valid=valid.astype(bool)
    good=hit.astype(bool)&valid
    miss=valid&~good
    pos=np.arange(7)[None,None,:]
    reach=np.zeros_like(valid)
    # Reference path is reconstructed independently of the native verification path.
    for i,z in enumerate(n):
        j=0
        while j<z:
            count=int(good[i,j].cumprod().sum())
            reach[i,j,:min(count+1,7)]=True
            j+=1+count
    reach&=valid
    assert (reach[:,:,0].sum(1)==checks).all()
    T=int((n+1).sum())
    N=int(checks.sum())
    eligible={
        'base':False,'first':pos==0,'second':pos==1,'first_two':pos<2,'later':pos>=2,
        'covered':cov>0,'missing':cov==0,'covered_first':(pos==0)&(cov>0),
        'rank_two':(rank==2)&(cov>0),'top_three':(rank<=3)&(cov>0),
        'selector_tie_or_win':(gap<=0)&(cov>0),'gap_le_05':gap<=.5,'gap_le_1':gap<=1,
        'gap_le_2':gap<=2,'gap_le_3':gap<=3,'raw_top_32':rawrank<=32,
        'novel_han':(novel>0)&(han>0),'han':han>0,'p90':p>=.9,
        'focus_first':(pos==0)&(p>=.9)&(novel>0)&(han>0),
        'focus':(p>=.9)&(novel>0)&(han>0),'all':True}
    events=reach&miss
    out={}
    rates=[.1,.25,.5,1.]
    for name,allowed in eligible.items():
        fix=miss&allowed
        base=good[None]+fix[None]*np.array(rates)[:,None,None,None]
        costs=expected(base,n)
        if name=='base':assert np.array_equal(costs[0],checks)
        if name=='all':assert np.array_equal(costs[-1],(n+7)//8)
        vals=costs.sum(1)
        out[name]=dict(reached_errors=int((events&allowed).sum()),checks=vals.tolist(),
                   relative_al_pct=((N/vals-1)*100).tolist(),
                   full_repair_checks_per_answer=costs[-1].astype(int).tolist())
    def threshold(subset):
        if out[subset]['relative_al_pct'][-1]<20:return None
        lo,hi=0.,1.
        for _ in range(16):
            mid=(lo+hi)*.5
            val=expected(good[None]+(miss&eligible[subset])[None]*mid,n).sum()
            if N/val>=1.2:hi=mid
            else:lo=mid
        return [lo,hi]
    return dict(rows=m,tokens=T,checks=N,al=T/N,all_errors=int(events.sum()),
        reached=reach.sum((0,1)).tolist(),failures=events.sum((0,1)).tolist(),rates=rates,
        threshold_20pct={k:threshold(k) for k in ['first','first_two','covered','gap_le_2','all']},
        cases=out)

def main():
    d=read(HOME/'summary.json')
    checked(HOME/'decisions.npz',d['decisions'])
    checked(HERE/'opportunity.py',d['script'])
    assert d['split']=='validation'
    rows=d.pop('rows')
    arr=np.load(HOME/'decisions.npz')['x']
    assert np.isfinite(arr).all() and len(arr)==sum(r['n'] for r in rows)
    per=np.split(arr,np.cumsum([r['n'] for r in rows])[:-1])
    report={}
    for lang in ['zh','en','ja','ko','code']:
        part=[(r,x) for r,x in zip(rows,per,strict=True) if r['response']==lang]
        r=analyze(*zip(*part))
        report[lang]=r
        print(lang,r['rows'],r['checks'],round(r['al'],3),r['failures'])
        if lang=='zh':
            print('20%',r['threshold_20pct'])
            for k,o in r['cases'].items():print(k,o['reached_errors'],np.round(o['relative_al_pct'],2))
    write(DEST/'opportunity.json',dict(source=d,analysis=sha(HERE/'analyze_opportunity.py'),
            ids_by_answer_language={l:[r['id'] for r in rows if r['response']==l] for l in report},results=report))

if __name__=='__main__':main()
