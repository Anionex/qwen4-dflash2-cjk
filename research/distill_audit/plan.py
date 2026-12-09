"""Specify training exposure and controls without consulting draft scores."""
from pathlib import Path
from collections import defaultdict, Counter
import hashlib, json, random
W=Path('.run/backup/cloud/work')
S=W/'scale'
OUT=Path('.run/analysis/distill-audit')
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def bank(name):return {r['id']:r for r in map(json.loads,(S/'indices'/(name+'.jsonl')).open())}
def read(f):return json.loads(f.read_text())
def choose(ids,n,key):
    return sorted(random.Random('distill-audit/v1/'+key).sample(sorted(ids),min(n,len(ids))))

def plan():
    check=['runs','kl','dual','sharp']
    homes=[S/k/'C' for k in check]
    runs=[read(h/'run.json') for h in homes]
    assert len({sha(h/'schedule.json') for h in homes})==1
    for key in ('init','train','bindings','config','val'):
        assert len({r['sha256'][key] for r in runs})==1
    sched=read(S/'kl/C/schedule.json')
    C,AB,V,R=map(bank,['C','AB','val','replay'])
    assert not (set(V)&(set(C)|set(AB)))
    assert not {tuple(R[i]['prompt_ids']) for i in C}&{tuple(R[i]['prompt_ids']) for i in set(AB)-set(C)}
    visits=defaultdict(list)
    credit=defaultdict(list)
    soft=defaultdict(list)
    for u,update in enumerate(sched):
        for v in update:
            i=v['id']
            assert C[i]['input_sha256']==v['ids_sha256']
            off=[a-v['prompt_tokens'] for a in v['anchors']]
            visits[i].append(off)
            credit[i].append(dict(group=str(u+1),off=off,hash=v['ids_sha256']))
    assert set(C)==set(visits)
    pools=defaultdict(lambda:[[],[]])
    for i,r in AB.items():
        if r['lang'] not in ('zh','en'):continue
        if i in C:assert r['input_sha256']==C[i]['input_sha256']
        pools[(r['lang'],R[i]['source'],r['scenario'])][int(i not in C)].append(i)
    pairs=[]
    for key,(seen,new) in sorted(pools.items()):
        seen=set(seen)
        for j in sorted(new,key=lambda i:(-AB[i]['assistant_tokens'],i)):
            if not seen:break
            i=min(seen,key=lambda k:(abs(AB[k]['assistant_tokens']-AB[j]['assistant_tokens']),
                                    abs(AB[k]['prompt_tokens']-AB[j]['prompt_tokens']),k))
            seen.remove(i)
            pairs.append([i,j])
            used={a for visit in visits[i] for a in visit}
            remaining=set(range(AB[i]['assistant_tokens']-1))-used
            for r,group,off in [(i,'seen',visits[i][0]),(i,'other',choose(remaining,48,i)),
                                (j,'unused',choose(range(AB[j]['assistant_tokens']-1),48,j))]:
                if off:soft[r].append(dict(group=group,off=off,hash=AB[r]['input_sha256']))
    for i,r in V.items():
        if r['lang'] in ('zh','en'):
            soft[i].append(dict(group='val',off=list(range(r['assistant_tokens']-1)),hash=r['input_sha256']))
    print('match',Counter(AB[i]['lang'] for i,j in pairs))
    for group in ['credit','soft']:
        d=credit if group=='credit' else soft
        print(group,len(d),sum(len(r['off']) for rows in d.values() for r in rows))
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'plan.json').write_text(json.dumps(dict(soft=soft,credit=credit,pairs=pairs,
        train=sha(S/'indices/C.jsonl'),schedule=sha(S/'kl/C/schedule.json'),
        index={k:sha(S/f'indices/{k}.jsonl') for k in ['C','AB','val','replay']}),sort_keys=True))

if __name__=='__main__':plan()
