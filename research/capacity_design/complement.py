"""Measure how much candidate diversity can buy on identical validation prefixes.

The three oracles use the reference continuation. They never run in a server.
An anchor oracle may only choose an existing whole seven-token proposal sequence.
"""
import argparse
import itertools
from pathlib import Path

import numpy as np
from analyze_factor import D, digest, evaluate_trace
from analyze_micro import DEST, read, sha, write
from release_panel import PLAN, checkpoint


def prefix_lengths(row):
    n = row['counts']['tokens']
    raw = np.frombuffer(bytes.fromhex(row['masks']), dtype='u1').reshape(n-1,3)
    assert np.all((raw[:,0] & raw[:,2]) == raw[:,0])
    return np.stack([((raw[:,0] & ((1 << j)-1)) == (1 << j)-1)
                     for j in range(1,8)]).sum(axis=0)


def calls(lengths):
    i = count = 0
    while i < len(lengths):
        i += int(lengths[i])+1
        count += 1
    return count


def best_path(table):
    """Oracle DP. Deliberately shortening a proposal is disallowed."""
    n = table.shape[1]
    value = [0] * (n+8)
    for i in range(n-1,-1,-1):
        value[i] = 1 + min(value[i+int(k)+1] for k in table[:,i])
    return value[0]


def load(name):
    tag, step = PLAN[name]
    proof = checkpoint(tag, step)
    d = D/tag
    p = read(d/'protocol.json')
    assert digest(p) == proof['protocol']
    old, new = [read(d/'evaluation'/(k+'-dev.json')) for k in ('base', 'B-'+str(proof['step']))]
    for x in (old,new):
        assert x['sha256'] == digest(x['rows']) and x['protocol'] == proof['protocol']
        assert x['cohort']=='dev' and x['independent_walk'] and x['ids']==old['ids']
    assert new['sha256']==proof['validation'] and new['checkpoint']==proof['canonical']
    assert new['driver']==old['driver']==sha(Path(__file__).with_name('factor_eval.py'))
    return p['bank_receipt']['valid']['recipe'],proof,old['rows'],new['rows']


def compare_one(reference, runs):
    heads = []
    real = {}
    for name, row in [('incoai',reference), *runs.items()]:
        assert all(row[k] == reference[k] for k in ('id','lang','response','bucket','offsets','scenario','focus'))
        n = row['counts']['tokens']
        assert n == reference['counts']['tokens']
        amounts = prefix_lengths(row)
        descriptors = evaluate_trace(dict(row, tokens=n, prompt_tokens=1),n)
        assert descriptors['verifies'] == row['counts']['checks'] == calls(amounts)
        heads.append(amounts)
        real[name] = dict(calls=descriptors['verifies'], misses=descriptors['first_failure'],
                          missing=descriptors['coverage_miss'], ranking=descriptors['ranking_miss'])
    t = np.stack(heads)
    pos = reference['offsets']
    base = t[0,pos]
    best = t[:,pos].max(0)
    worst = t[:,pos].min(0)
    oracles = dict(per_answer=min(v['calls'] for v in real.values()),
                   longest=calls(t.max(0)), dynamic=best_path(t))
    assert oracles['dynamic'] <= min(oracles.values()) <= real['incoai']['calls']
    return dict(id=reference['id'], lang=reference['lang'], answer=reference['response'],
                bucket=reference['bucket'], tokens=n, real=real, **oracles,
                anchors=len(pos), different=int((best!=worst).sum()),
                zero=int((base==0).sum()), always_zero=int((best==0).sum()),
                rescue_first=int(((base==0)&(best>=1)).sum()),
                one=int((base==1).sum()), rescue_second=int(((base==1)&(best>=2)).sum()))


def summarize(rows):
    n = len(rows)
    labels = list(rows[0]['real'])
    keys = ['per_answer','longest','dynamic']
    matrix = np.asarray([[r['tokens'],*[r['real'][m]['calls'] for m in labels],*[r[k] for k in keys]]
                         for r in rows],dtype=np.int64)
    weights = np.random.default_rng(2026120916).multinomial(n, np.full(n,1/n), size=5000)
    allcounts = np.vstack([matrix.sum(0), weights @ matrix])
    results = {}
    for i,name in enumerate(labels+keys,1):
        delta = 100*(allcounts[:,1]/allcounts[:,i]-1)
        results[name] = dict(calls=int(allcounts[0,i]),al=float(allcounts[0,0]/allcounts[0,i]),
            pct=[float(delta[0]),*np.quantile(delta[1:],[.025,.975]).tolist()])
        if name in labels:
            for kind in ('misses','missing','ranking'):
                results[name][kind] = np.sum([r['real'][name][kind] for r in rows],axis=0).tolist()
    counts = {k: sum(r[k] for r in rows) for k in
              ('tokens','anchors','different','zero','always_zero','rescue_first','one','rescue_second')}
    assert counts['always_zero'] + counts['rescue_first'] == counts['zero']
    return dict(answers=n,counts=counts,results=results)


def analyze(names, long_only=False):
    sources = {}
    raw = {}
    reference = {}
    recipes = set()
    for name in names:
        binding,proof,base,cand = load(name)
        recipes.add(binding)
        sources[name] = proof
        raw[name] = {v['id']:v for v in cand}
        for v in base:
            # Exact reference features, native offsets and baseline predictions must match.
            if v['id'] in reference:
                assert v==reference[v['id']]
            else:
                reference[v['id']]=v
    assert len(recipes)==1
    subset = sorted(i for i,v in reference.items() if (v['bucket']!='short')==long_only)
    assert len(subset)==(20 if long_only else 100)
    paired = [compare_one(reference[i],{m:r[i] for m,r in raw.items()}) for i in subset]
    groups = {'actual_zh':[r for r in paired if r['answer']=='zh'], 'all':paired}
    for lang in ('zh','ja','ko','en','code'):
        groups[lang]=[r for r in paired if r['lang']==lang]
    stats={g:summarize(l) for g,l in groups.items()}
    return dict(models=sources,recipe=next(iter(recipes)),ids=digest(subset),long_only=long_only,
                driver=sha(Path(__file__)),paired=paired,groups=stats)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('names',nargs='+',choices=PLAN)
    p.add_argument('--long',action='store_true')
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    assert len(set(args.names))==len(args.names)
    study=analyze(args.names,args.long)
    if args.out:
        write(args.out,study)
    for g in ['actual_zh','all']:
        d=study['groups'][g]
        print(g,d['counts'])
        for m,x in d['results'].items():
            print(m,round(x['al'],3),np.round(x['pct'],2),
                  x.get('missing',[])[:2],x.get('ranking',[])[:2])
