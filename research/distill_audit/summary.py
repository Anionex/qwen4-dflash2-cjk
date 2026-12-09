"""Cross-check auxiliary controls, clustered AL changes and evidence identities."""
import hashlib
import numpy as np
from analyze import read,dump,sha,weight,W,S,OUT,HERE,R,vp,boot,ci,ALL,N

def main():
    groups={}
    requests,pos,_,_,meta=R.read_bank(OUT.parent/'cross-v1','main01',R.vocabulary(),True)
    q={x['id']:x for x in requests if x['scenario']!='copy'}
    points=[x for x in pos if x['id'] in q and x['kind']=='novel' and x['lang']=='zh'
            and x['slot']==1 and 'uniform_hit' in x]
    assert len(points)==5938
    cells=np.array([x['input_lang']+'-'+x['scenario'] for x in points])
    scenes=np.array([x['scene'] for x in points])
    labels=['CE400','KL400','Greedy400','Dual300']
    docs={k:read(OUT/f'walk-{k}.json') for k in ALL}
    docs.update({k:read(OUT/f'control-{k}.json') for k in labels})
    by_order={}
    for k,d in docs.items():
        assert vp.digest(d['rows'])==d['rows_sha256'] and d['recipe']==meta['recipe']
        assert d['replay_sha256']==sha(HERE.parents[1]/'scripts/validation_prefix.py')
        if k in labels:
            assert d['script']==sha(HERE/'controls.py')
            trip=read(S/d['relative']/'roundtrip.json')
            assert trip['export_sha256']==d['sha256'] and trip['bitwise_equal']
        else:assert d['sha256']==weight(k)
        traces={r['id']:bytes.fromhex(r['masks']) for r in d['rows']}
        assert set(traces)==set(q)
        by_order[k]=np.array([[traces[x['id']][3*(x['j']-1)+j]&1 for x in points] for j in range(3)],dtype=float)
    init=by_order['init']
    scenarios=sorted(set(scenes))
    ix={s:i for i,s in enumerate(scenarios)}
    draws=np.vstack((np.ones(len(ix)),np.random.default_rng(20261209).multinomial(len(ix),np.full(len(ix),1/len(ix)),size=N)))
    for k,d in docs.items():
        h,r,c=by_order[k]
        b=boot(scenes,cells,dict(hit=h,raw=r,covered=c,change=h-init[0],coverage_change=c-init[2],
               vs_ce400=h-by_order['CE400'][0]))
        tr=[vp.evaluate_trace(row,128) for row in d['rows'] if row['lang']=='zh']
        counts=np.zeros((len(ix),4))
        for row in tr:
            counts[ix[q[row['id']]['scene']]]+=[row['tokens'],row['verifies'],row['reached'][1],row['reached'][2]]
        sums=draws@counts
        al=sums[:,0]/sums[:,1]
        if k=='init':ref=al
        groups[k]=dict(balanced=b,al=ci(al),al_ratio=ci(al/ref-1),counts=sums[0].tolist(),
               delta_hit=[int((h>init[0]).sum()),int((h<init[0]).sum())],
               delta_covered=[int((c>init[2]).sum()),int((c<init[2]).sum())],
               out_to_hit=int(((init[2]==0)&(h==1)).sum()))
        print(k,*[round(v[0],5) for v in (b['hit'],b['covered'],b['change'])], [round(i,5) for i in groups[k]['al_ratio']])
    old=read(HERE.parents[1]/'evidence/online/selection-11.json')
    proof=read(OUT/'selection-audit.json')
    assert old['split']=='validation' and old['winner']==proof['winner']=='MixEarly'
    assert old['candidate_sha256']==proof['sha256']==weight('mix')
    online={}
    for name in ['CE400','Greedy400','FullMatched200','FullObserved200','Sharp500','MixEarly','Joint100','Joint200']:
        v=old['candidates'][name]
        alias={'MixEarly':'mix','Sharp500':'sharp'}.get(name,name)
        if alias in docs:assert v['weights']==docs[alias]['sha256']
        online[name]={k:v[k+'_by_language']['zh']-1 for k in ['speed','al']}
    dump('controls-summary',dict(controls=groups,historical_online=online))
    files=sorted(p for p in OUT.iterdir() if p.suffix in ['.npz','.json'] and
            'summary' not in p.name and p.name not in ['selection-audit.json','results.json'])
    expected=''.join(sha(p)+'  '+p.name+'\n' for p in files)
    assert len(files)==42
    (OUT/'raw.sha256').write_text(expected)
    print('Raw evidence',len(files),hashlib.sha256(expected.encode()).hexdigest())

if __name__=='__main__':main()
