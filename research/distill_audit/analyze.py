"""Validate and reduce frozen runs. Run from the local project root."""
import json,sys
from pathlib import Path
import numpy as np
from plan import W,S,OUT,read,bank,sha

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cross_language'))
import records as R
import validation_prefix as vp

G=read(OUT/'plan.json')
TAGS=['init','ce','kl','dual','sharp']
ALL=TAGS+['mix']
HOMES=dict(ce='runs',kl='kl',dual='dual',sharp='sharp')
N=5000
def dump(name,data):
    (OUT/(name+'.json')).write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def load(mode,k):
    path=OUT/(mode+'-'+k)
    meta=read(path.with_suffix('.json'))
    assert meta['data_sha256']==sha(path.with_suffix('.npz'))
    assert meta['script']==sha(HERE/('order.py' if k=='order' else 'frozen.py'))
    if k=='order':assert meta['driver']==sha(HERE/'frozen.py')
    else:
        assert meta['sha256']==weight(k) and meta['init']==weight('init')
        assert meta['recipe']==(read(OUT.parent/'cross-v1/main01/recipe.json')['sha256'] if mode=='cross' else sha(OUT/'plan.json'))
    a=np.load(path.with_suffix('.npz'))['values']
    assert len(a)==sum(r[-1] for r in meta['records']) and np.isfinite(a).all()
    return meta['records'],dict(zip(meta['keys'],a.T))
def weight(k):
    if k=='init':return read(S/'kl/C/run.json')['sha256']['init']
    p=W/'blends/CE-Early100' if k=='mix' else S/HOMES[k]/'C/step-000500'
    trip=read(p/'roundtrip.json')
    assert trip['bitwise_equal']
    return trip['export_sha256']
def get(mode):
    tags=dict()
    records,base=load(mode,'init')
    for k in (ALL if mode=='cross' else TAGS if mode=='soft' else ['init','kl']):
        rows,d=load(mode,k)
        assert rows==records
        for j in ['target','sampled','offset','slot','pmax','entropy']:
            if j in base:assert np.array_equal(d[j],base[j])
        tags[k]=d
    if mode!='credit':
        rows,order=load(mode,'order')
        assert rows==records
        v=base['kl']-tags['kl']['kl'] if mode=='soft' else tags['kl']['logp']-base['logp']
        np.testing.assert_allclose(order['gain'],v,atol=3e-5)
        return records,tags,order
    return records,tags

def ci(x):
    return [float(x[0]),*np.quantile(x[1:],[.025,.975]).tolist()]
def boot(group,cell,vectors,n=N):
    """Pool positions within cells, equal-weight cells. Cluster resample requests or scenes."""
    _,g=np.unique(group,return_inverse=True)
    _,c=np.unique(cell,return_inverse=True)
    ng,nc=g.max()+1,c.max()+1
    draws=np.vstack([np.ones(ng),np.random.default_rng(20261209).multinomial(ng,np.full(ng,1/ng),size=n)])
    x=np.zeros((ng,nc,len(vectors)+1))
    np.add.at(x,(g,c),np.column_stack([np.ones(len(g)),*vectors.values()]))
    z=(draws@x.reshape(ng,-1)).reshape(-1,nc,x.shape[-1])
    assert (z[:,:,0]>0).all()
    rates=(z[:,:,1:]/z[:,:,:1]).mean(axis=1)
    return {k:ci(x) for k,x in zip(vectors,rates.T)}
def basic(v,m):
    return {k:float(x[m].mean(dtype=np.float64)) for k,x in v.items()
            if k not in ('offset','slot','sampled','target','credit_equal','rank')}
def net(first,last,m):
    return [int((m&(last>first)).sum()),int((m&(last<first)).sum())]
def sliced(tags,mask,order=None):
    init=tags['init']
    summary={}
    for k,v in tags.items():
        summary[k]=dict(**basic(v,mask),n=int(mask.sum()),p_teacher_token=float(np.exp(v['logp'][mask]).mean()),
                net_hit=net(init['hit'],v['hit'],mask),net_in=net(init['covered'],v['covered'],mask),
                median_rank=float(np.median(v['rank'][mask])),beyond128=float((v['rank'][mask]>128).mean()))
    if order is not None:summary['counterfactual']=basic(order,mask)
    return summary

def soft():
    rows,tags,order=get('soft')
    ids,lang,group=np.repeat([r[:3] for r in rows],[r[-1] for r in rows],axis=0).T
    base,post,ce=map(tags.get,['init','kl','ce'])
    r=bank('replay')
    assert all(sha(S/f'indices/{k}.jsonl')==h for k,h in G['index'].items())
    vocab=R.vocabulary()
    novel=[]
    n=0
    for i,l,g,count in rows:
        rec=r[i]
        past=set(rec['prompt_ids'])
        for j in range(n,n+count):
            pos=int(base['offset'][j])+1
            assert rec['output_ids'][pos]==base['sampled'][j]
            token=int(base['target'][j])
            lex=bool((R.HAN if l=='zh' else R.LATIN).search(vocab.get(token,b'').decode('utf8','replace')))
            novel.append(lex and token not in past and token not in rec['output_ids'][:pos])
        n+=count
    novel=np.asarray(novel)
    out={}
    for l in ['zh','en']:
        for g in ['seen','other','unused','val']:
            m=(lang==l)&(group==g)
            b=out[l+'-'+g]=dict(samples=len(set(ids[m])),all=sliced(tags,m,order),
                  agreement=float((base['sampled'][m]==base['target'][m]).mean()))
            v=dict(kl=base['kl']-post['kl'],overlap=post['overlap']-base['overlap'],
                hit=post['hit']-base['hit'],coverage=post['covered']-base['covered'],
                vs_ce=post['hit']-ce['hit'],kl_vs_ce=ce['kl']-post['kl'],
                shape=order['shape'],rank=order['order'],fixed=order['fixed_order'])
            b['cluster']=boot(ids[m],np.zeros(m.sum()),{k:x[m] for k,x in v.items()})
            for key,sl in [('raw_hit',base['raw']==1),('inside',(base['covered']==1)&(base['raw']==0)),
                           ('outside',base['covered']==0),('novel',novel),('novel90',novel&(base['pmax']>=.90))]:
                if (m&sl).any():b[key]=sliced(tags,m&sl,order)
    dump('soft-summary',out)
    print('soft',[(g,round(out['zh-'+g]['all']['kl']['kl'],5)) for g in ['seen','unused','val']])
    return out

def cross():
    rows,tags,order=get('cross')
    folder=OUT.parent/'cross-v1'
    req,pos,_,_,meta=R.read_bank(folder,'main01',R.vocabulary(),True)
    p=[x for x in pos if x['slot']==1 and x['scenario']!='copy' and 'uniform_hit' in x]
    b=tags['init']
    assert np.array_equal(np.repeat([r[0] for r in rows],[r[-1] for r in rows]),[x['id'] for x in p])
    assert np.array_equal(b['offset']+1,[x['j'] for x in p])
    assert np.array_equal(b['target'],[x['token'] for x in p])
    getp=lambda k:np.array([x[k] for x in p])
    task=getp('scenario')
    cell=np.array([x['scenario']+'/'+x['input_lang'] for x in p])
    scene=getp('scene')
    out=dict(replayed=len(p),mismatches={},groups={})
    for k in ALL:
        doc=read(OUT/f'walk-{k}.json')
        assert doc['script']==sha(HERE/'walk.py') and doc['sha256']==weight(k)
        assert doc['rows_sha256']==vp.digest(doc['rows']) and doc['recipe']==meta['recipe']
        traces={r['id']:bytes.fromhex(r['masks']) for r in doc['rows']}
        t=tags[k]
        for idx,col in enumerate(['hit','raw','covered']):
            t['walk_'+col]=np.array([traces[x['id']][3*(x['j']-1)+idx]&1 for x in p],dtype=float)
        out['mismatches'][k]={col:int((t[col]!=t['walk_'+col]).sum()) for col in ['hit','raw','covered']}
        if k=='init':
            assert np.array_equal(t['walk_hit'],getp('uniform_hit'))
            out['mismatches']['live']={col:int((t['walk_'+col]!=getp(col)).sum()) for col in ['hit','covered']}
    for l in ['zh','en']:
        lang=getp('lang')==l
        novel=getp('kind')=='novel'
        for name,sel in [('all',lang),('novel',lang&novel),('novel90',lang&novel&(getp('pmax')>=.9)),
                         ('novel99',lang&novel&(getp('pmax')>=.99)),('free',lang&novel&(task=='free')),
                         ('rewrite',lang&novel&(task=='rewrite')),('miss16',lang&novel&(b['walk_covered']==0)),
                         ('wrong',lang&novel&(b['walk_hit']==0)),('correct',lang&novel&(b['walk_hit']==1))]:
            group=out['groups'][l+'-'+name]=dict(n=int(sel.sum()),pooled=sliced(tags,sel,order))
            stats={}
            for k,t in tags.items():
                for f in ('walk_hit','walk_covered','walk_raw','logp','hit','covered','margin'):
                    stats[k+'_'+f]=t[f]
                    if k!='init':stats[k+'_diff_'+f]=t[f]-b[f]
                group['pooled'][k]['walk_hit_net']=net(b['walk_hit'],t['walk_hit'],sel)
                group['pooled'][k]['walk_in_net']=net(b['walk_covered'],t['walk_covered'],sel)
            stats.update(order)
            for k in ('kl','dual','sharp'):
                stats[k+'_vs_ce']=tags[k]['walk_hit']-tags['ce']['walk_hit']
            if name in ('novel','all','free','rewrite','novel90','novel99'):
                group['balanced']=boot(scene[sel],cell[sel],{k:v[sel] for k,v in stats.items()})
            if name=='novel':
                group['rank_bins']={}
                for lo,hi in [(1,1),(2,4),(5,16),(17,32),(33,128),(129,248320)]:
                    mask=sel&(b['rank']>=lo)&(b['rank']<=hi)
                    group['rank_bins'][str(lo)]=sliced(tags,mask,order)
    out['walks']={}
    for k in ALL:
        doc=read(OUT/f'walk-{k}.json')
        tr=[vp.evaluate_trace(r,128) for r in doc['rows']]
        out['walks'][k]={l:vp.summary([x for x in tr if x['lang']==l]) for l in ['zh','en']}
    dump('cross-summary',out)
    print('cross',out['mismatches'])
    return out

if __name__=='__main__':
    for name in sys.argv[1:]:{'soft':soft,'cross':cross}[name]()
