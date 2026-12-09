"""Paired first-slot exposure contrast on the same held-out continuations.

The two schedules visit the exact same training responses but different offsets.
Being matched on the previous token is a descriptive stratum, not a randomized
treatment. The weights can also change through every other supervised position.
"""
from pathlib import Path
import argparse
import numpy as np
from analyze_factor import D, digest
from analyze_micro import DEST, read, sha, write
from shared_errors import aligned, exposure, native, records


def conditional(ledger, kind, seed):
    rows = np.array(ledger, dtype=np.int64)
    balanced = rows.sum(0)
    n = len(rows)
    weights = np.random.default_rng(seed).multinomial(n, np.full(n,1/n), size=5000)
    draws = weights@rows
    draws = draws[draws[:,0] > 0]
    if not balanced[0]:
        return {'n':0}
    def effect(j):
        sample = 100*draws[:,j]/draws[:,0]
        return [float(100*balanced[j]/balanced[0]),*np.quantile(sample,[.025,.975]).tolist()]
    return dict(n=int(balanced[0]),answers=int((rows[:,0]>0).sum()),kind=kind,
        first_pp=effect(1),coverage_pp=effect(2),unary_pp=effect(3),
        gained=int(balanced[4]),lost=int(balanced[5]),raw_by_answer=rows.tolist())


def contrast(a,b,step,prefix,reply,meta,inputs):
    ids = sorted(meta)
    files = []
    trigrams = {}
    for i in ids:
        trigrams[i] = [(reply[i][j-1] if j else prefix[i][-1],reply[i][j],reply[i][j+1])
                       for j, *_ in meta[i]['visits']]
    needed = set(t for r in trigrams.values() for t in r)
    for name in [a,b]:
        folder = D/name
        p = read(folder/'protocol.json')
        assert p['tag']==name
        sched = read(folder/'schedule.json')
        assert digest(sched)==p['schedule']['sha256']
        same = digest([[{k: v for k,v in r.items() if k not in ('slots','prediction_slots','anchors')}
                       | dict(n=len(r['anchors'])) for r in batch] for batch in sched])
        trace = read(folder/'evaluation'/f'B-{step}-dev.json')
        assert trace['protocol']==digest(p) and trace['sha256']==digest(trace['rows'])
        assert trace['driver']==sha(Path(__file__).with_name('factor_eval.py'))
        assert not set(meta)&{r['id'] for batch in sched for r in batch}
        ledger = {r['id']:r for r in trace['rows'] if r['id'] in meta}
        assert set(ledger)==set(meta)
        counts=exposure(dict(tag=name,step=step),inputs,needed)
        files.append((same,p,ledger,counts))
    (x,p,left,l),(y,q,right,r) = files
    assert x==y==q['identical_visits'] and digest(p)==q['matched']
    assert p['bank_receipt']==q['bank_receipt'] and p['terms']==q['terms'] and p['lr']==q['lr']
    out={}
    for k,label in enumerate(['unigram','bigram','trigram']):
        for category in ('exposed_once_side','only_random','only_tiled','both','neither','more_exposure'):
            rows = []
            for i in ids:
                vector = [0]*6
                for j,ng in enumerate(trigrams[i]):
                    pos = meta[i]['visits'][j][0]
                    assert left[i]['offsets'][j]==right[i]['offsets'][j]==pos
                    a1,a2=l[ng][k],r[ng][k]
                    condition = dict(exposed_once_side=bool(a1)!=bool(a2),only_random=a1>0==a2,
                        only_tiled=a2>0==a1,both=a1>0 and a2>0,neither=a1==a2==0,
                        more_exposure=a1!=a2)[category]
                    if not condition:
                        continue
                    u,v = [native(s[i]['masks'],pos) for s in [left,right]]
                    if category in ('exposed_once_side','more_exposure') and a1>a2:
                        u,v=v,u
                    vector[0]+=1
                    vector[1]+=v[0]-u[0]
                    vector[2]+=v[2]-u[2]
                    vector[3]+=v[1]-u[1]
                    vector[4]+=int(v[0] and not u[0])
                    vector[5]+=int(u[0] and not v[0])
                rows.append(vector)
            out[label+'_'+category]=conditional(rows,category,2026120919)
    return out


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=DEST/'coverage-exposure.json')
    opt=p.parse_args()
    home=D.parent
    train = aligned(home/'fresh01')
    dev = aligned(home/'valid01')
    assert train.keys().isdisjoint(dev)
    f = home/'stage2400'
    proof=read(f/'stage.json')['valid']['hash']
    meta={r['id']:r for r in records(f/'valid.jsonl',proof) if r['response']=='zh'}
    assert len(meta)==57
    prefix={k:v[0] for k,v in dev.items()}
    reply={k:v[1] for k,v in dev.items()}
    results={}
    for step in (1600,3200,4800,6400):
        estimates=contrast('window6400-03','coverage6400-03',step,prefix,reply,meta,train)
        for kind in ('unigram','bigram','trigram'):
            item=estimates[kind+'_exposed_once_side']
            print(step,kind,item['n'],item.get('gained'),item.get('lost'),
                  np.round(item.get('first_pp',[]),3),np.round(item.get('coverage_pp',[]),3),flush=True)
        results[step]=estimates
    write(opt.out,dict(ids=sorted(meta),results=results,script=sha(Path(__file__)),
                       counts=sha(Path(__file__).with_name('shared_errors.py'))))


if __name__=='__main__':
    main()
