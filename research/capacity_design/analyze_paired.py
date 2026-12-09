"""Audit the locked 2x2 design and resample seeds and complete scene clusters."""
from pathlib import Path
import numpy as np
import hashlib, json
from analyze_micro import ROOT,HERE,DEST,read,write,sha,checked

HOME=ROOT/'.run/analysis/capacity-v1/a'
X=HOME/'cross-results'
LOCKED='5ace47f9034c35e18dde74f1a669e13403d782f018c63c3941f2a2692259be7d'
SEEDS=[719,2026,3457,9323,16843]
CELLS=['zh-rewrite','en-rewrite','zh-free','en-free']
CONTRASTS={'B-A':[-1,1,0,0],'D-B':[0,-1,0,1],'C-A':[-1,0,1,0],
           'D-C':[0,0,-1,1],'interaction':[1,-1,-1,1]}

def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def load(name,seed=None,arm=None):
    j=read(X/(name+'.json'))
    cfg=j['config']
    assert cfg['layout']==LOCKED
    f=X/(name+'.npz')
    checked(f,j['sha'])
    values=np.load(f)['values']
    assert values.shape==(31904,8) and np.isfinite(values).all() and (values[:,4]==1).all()
    meta=dict(checkpoint=cfg['weights'],raw=j['sha'])
    if seed is not None:
        path=HOME/'factor'/f'paired600-s{seed}'
        p=read(path/'protocol.json')
        final=read(path/arm/'final.json')
        assert p['steps']==256 and p['seed']==cfg['seed']==seed and cfg['arm']==final['arm']==arm
        assert p['batch']==4 and p['anchors']==48 and p['lr']==1e-5 and p['exclusive']
        assert set(p['arms'])==set('ABCD') and p['checkpoints']==[256]
        assert digest(p)==final['identity']==cfg['protocol']
        plan=read(path/'schedule.json')
        assert digest(plan)==p['schedule']['sha256']==final['schedule']
        assert not set(p['cal']['ids'])&{v['id'] for t in plan for v in t}
        assert final['width']==cfg['width']==(9216 if arm in 'CD' else 6144)
        assert (final['coefficient']>0)==(arm in 'BD')
        log=path/arm/'progress.jsonl'
        checked(log,final['log'])
        events=list(map(json.loads,log.read_text().splitlines()))
        assert [v['step'] for v in events]==list(range(1,257)) and events[-1]['sha256']==cfg['weights']
        assert sum(v['anchors'] for v in events)==p['schedule']['anchors']
        assert sum(v['focus'] for v in events)==p['schedule']['focus']
        meta.update(seed=seed,arm=arm,schedule=p['schedule'],protocol=cfg['protocol'],
                    gpu_seconds=final['gpu_seconds'],trainable=final['trainable'],clipped=final['clipped'],
                    elapsed=final['elapsed'],width=final['width'],coefficient=final['coefficient'])
    return values,meta

def bootstrap(counts,den):
    # Arm x seed x scene x cell. The same sampled scene counts apply to all seeds.
    rng=np.random.default_rng(12092026)
    mats=np.array(list(CONTRASTS.values()),dtype=float)
    center=(counts.sum(2)/den.sum(0)).mean(-1)*100
    effect=mats@center
    draws=[]
    for _ in range(40):
        sc=rng.multinomial(96,np.ones(96)/96,size=500)
        sd=rng.multinomial(5,np.ones(5)/5,size=500)/5.
        assert (sc@den>0).all()
        numerator=np.einsum('asnc,bn->basc',counts,sc,optimize=True)
        means=(np.einsum('basc,bs->bac',numerator,sd,optimize=True)/(sc@den)[:,None,:]).mean(-1)
        draws.append(means@mats.T*100)
    ci=np.quantile(np.concatenate(draws),[.0125,.9875],axis=0)
    return {key:dict(delta_pp=float(effect[k].mean()),by_seed_pp=effect[k].tolist(),
            ci975_pp=ci[:,k].tolist()) for k,key in enumerate(CONTRASTS)}

def main():
    checked(X/'layout.json',LOCKED)
    layout=read(X/'layout.json')
    checked(HERE/'cross_metrics.py',layout['script'])
    rows=layout['rows']
    assert len(rows)==768 and set(d['scene'] for d in rows)==set(range(1,97))
    def expand(key):return np.array([d[key] for d in rows for _ in d['offsets']])
    scene=expand('scene')-1
    cell=np.array([CELLS.index(d['question']+'-'+d['task']) for d in rows for _ in d['offsets']])
    zh=(expand('requested')=='zh')&(expand('response')=='zh')
    en=(expand('requested')=='en')&(expand('response')=='en')
    focus=zh&np.concatenate([d['focus'] for d in rows]).astype(bool)
    avail2=np.concatenate([np.array(d['offsets'])+2<d['tokens'] for d in rows])
    def group(v):
        return np.bincount((scene*4+cell)[focus],weights=v[focus],minlength=384).reshape(96,4)
    den=group(np.ones(len(scene)))
    assert den.sum(0).tolist()==[156,694,1614,1903]
    base,base_meta=load('base')
    native=np.concatenate([d['ref_accept'] for d in rows])
    assert (native!=base[:,0]).sum()==297
    def reduce(x,mask):
        v=x[mask].astype(float)
        a=base[mask]
        out=dict(n=len(v),kl=v[:,5].mean(),mean_accepted=v[:,0].mean(),
                 hit2=float((v[avail2[mask],0]>=2).mean()),two=int(avail2[mask].sum()))
        for k,t,g in [('coverage',v[:,2]>0,a[:,2]>0),('hit',v[:,0]>0,a[:,0]>0),
                      ('raw',v[:,1]>0,a[:,1]>0)]:
            out.update({k:float(t.mean()),k+'_gain':int((t&~g).sum()),k+'_loss':int((~t&g).sum())})
        return out
    def profile(x):
        return {k:reduce(x,mask) for k,mask in dict(zh=zh,en=en,focus=focus,other_zh=zh&~focus).items()}
    model_rows={}
    values=[]
    for arm in 'ABCD':
        arr=[]
        for seed in SEEDS:
            name=f'paired600-s{seed}-{arm}'
            x,m=load(name,seed,arm)
            assert np.array_equal(base[:,3:5],x[:,3:5])
            arr.append(x)
            model_rows[name]=dict(**m,metrics=profile(x))
        values.append(arr)
    table=np.array(values)
    summary={}
    for field,v,b in [('coverage',table[:,:,:,2],base[:,2]),('hit',table[:,:,:,0]>0,base[:,0]>0)]:
        g=np.array([[group(vv) for vv in sub] for sub in v])
        avg=(g.sum(2)/den.sum(0)).mean(1)
        summary[field]=dict(primary=field=='coverage',baseline_by_cell=(group(b).sum(0)/den.sum(0)).tolist(),
              arms={k:dict(mean=float(y.mean()),by_cell=y.tolist()) for k,y in zip('ABCD',avg)},
              contrasts=bootstrap(g,den))
        print(field,'base',np.round(np.mean(summary[field]['baseline_by_cell']),6),'arms',avg.mean(1).round(6))
        print({k:np.round([r['delta_pp'],*r['ci975_pp']],3).tolist() for k,r in summary[field]['contrasts'].items()})
    pairs={}
    for l,r in ['BA','DB','CA','DC']:
        a,b=[table['ABCD'.index(k)] for k in (l,r)]
        c,d=a[:,focus,2]>0,b[:,focus,2]>0
        pairs[l+'-'+r]=dict(coverage_gained=(c&~d).sum(1).tolist(),coverage_lost=(~c&d).sum(1).tolist())
    means={}
    for arm in 'ABCD':
        subset=[v for v in model_rows.values() if v['arm']==arm]
        means[arm]=dict(gpu_seconds=np.mean([v['gpu_seconds'] for v in subset]),
            metrics={lang:{k:float(np.mean([v['metrics'][lang][k] for v in subset]))
                for k in subset[0]['metrics'][lang]} for lang in subset[0]['metrics']})
        print(arm,'seconds',round(means[arm]['gpu_seconds'],3),
            'zh en',[[round(means[arm]['metrics'][l][k],6) for k in ('hit','kl','mean_accepted')] for l in ('zh','en')])
    out=dict(layout=LOCKED,panels=CELLS,opportunities=den.sum(0).astype(int).tolist(),
            protocol=sha(HERE/'paired_protocol.md'),seeds=SEEDS,paired_bootstrap=dict(draws=20000,seed=12092026),
            base=dict(**base_meta,metrics=profile(base),acceptance_mismatches=int((native!=base[:,0]).sum())),
            results=summary,comparisons=pairs,means=means,runs=model_rows)
    write(DEST/'paired600.json',out)

if __name__=='__main__':main()
