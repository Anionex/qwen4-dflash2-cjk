"""What is shared by token errors across validation drafts and training schedules?"""
import argparse
import base64
import json
import re
from collections import Counter
from pathlib import Path

from analyze_factor import D, digest
from analyze_micro import ROOT, sha, read, write
from complement import load
from online import LOCK, token_hash


def records(path, proof):
    assert sha(path) == proof
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def aligned(folder):
    meta = read(folder/'summary.json')
    rows = records(folder/'aligned.jsonl',meta['sha256']['aligned'])
    return {v['id']:(v['prompt_ids'],v['output_ids']) for v in rows}


def exposure(source, seq, needed):
    """Count token transitions at actual supervised first positions, repetitions included."""
    triples, pairs, words = Counter(), Counter(), Counter()
    possible = {k:{ids[-k:] for ids in needed} for k in (1,2,3)}
    body = read(D/source['tag']/'schedule.json')[:source['step']]
    total = 0
    for update in body:
        for row in update:
            prompt, reply = seq[row['id']]
            for a in row['anchors']:
                j = a-len(prompt)
                assert 0 <= j < len(reply)-1
                y = reply[j+1]
                total += 1
                if (y,) not in possible[1]:
                    continue
                words[y] += 1
                if (reply[j],y) not in possible[2]:
                    continue
                pairs[reply[j],y] += 1
                t = (reply[j-1] if j else prompt[-1], reply[j], y)
                if t in possible[3]:
                    triples[t] += 1
    assert total == source['step']*96
    return {ids:[words[ids[-1]], pairs[ids[-2:]], triples[ids]] for ids in needed}


def native(mask, pos):
    data = bytes.fromhex(mask)
    return tuple(int(bool(k&1)) for k in data[3*pos:3*pos+3])


def collect(names):
    here = D.parent
    snapshots = {m:load(m) for m in names}
    assert len({v[0] for v in snapshots.values()}) == 1
    profiles = {n:v[1] for n,v in snapshots.items()}
    maps = {n:{r['id']:r for r in v[3]} for n,v in snapshots.items()}
    reference = {r['id']:r for r in snapshots[names[0]][2] if r['response']=='zh' and r['bucket']=='short'}
    assert len(reference)==57
    for _,_,base,_ in snapshots.values():
        assert {r['id']:r for r in base if r['id'] in reference}==reference
    logs = {}
    valid = aligned(here/'valid01')
    for tag in ('fresh01','more01'):
        q = aligned(here/tag)
        assert not (q.keys() & logs.keys() or q.keys() & valid.keys())
        logs.update(q)
    path = ROOT/'.run/models/teacher/tiktoken.model'
    assert sha(path) == LOCK['teacher']['files'][path.name]['sha256']
    han = {int(b) for a,b in (r.split() for r in path.read_bytes().splitlines())
           if re.search('[\u3400-\u9fff]',base64.b64decode(a).decode('utf8','replace'))}
    f = here/'stage2400'
    meta = read(f/'stage.json')['valid']
    assert meta['recipe']==snapshots[names[0]][0]
    out = []
    for r in records(f/'valid.jsonl',meta['hash']):
        i = r['id']
        if i not in reference:
            continue
        ref = reference[i]
        prefix,reply = valid[i]
        assert token_hash(prefix+reply)==r['input_sha256']
        assert ref['offsets']==[a[0] for a in r['visits']]
        for j,p,_,k,focus in r['visits']:
            prev = (reply[j-1] if j else prefix[-1], reply[j], reply[j+1])
            high = p >= .90
            novel = prev[-1] not in prefix and prev[-1] not in reply[:j+1]
            script = prev[-1] in han
            assert bool(focus)==(novel and high and script)
            states = [native(x['masks'],j) for x in [ref, *[v[i] for v in maps.values()]]]
            hit, unary, covered = zip(*states)
            out.append(dict(id=i, offset=j, transition=prev, native_ok=(k>0),
                            first=bool(hit[0]), fixed=bool(max(hit)), high=high, novel=novel,
                            han=script, focus=bool(focus), unanimous_miss=not max(hit),
                            never_covered=not max(covered), always_covered=bool(min(covered)),
                            any_unary=bool(max(unary)), base_covered=bool(covered[0]),
                            first_hits=list(hit), coverage=list(covered)))
    needed = {r['transition'] for r in out}
    for key,p in profiles.items():
        counts = exposure(p, logs, needed)
        for r in out:
            r.setdefault('training',{})[key] = counts[r['transition']]
    for r in out:
        r.pop('transition')
        r['best_exposure'] = list(map(max, zip(*r['training'].values())))
    return out,profiles


def summarize(rows):
    def count(sub):
        c = Counter(positions=len(sub))
        for r in sub:
            c.update({k:int(r[k]) for k in ('native_ok','first','fixed','never_covered','always_covered',
                'base_covered','any_unary','high','han','novel','focus','unanimous_miss')})
            c['recovered_by_any'] += int(not r['first'] and r['fixed'])
            c['covered_but_unresolved'] += int(r['unanimous_miss'] and not r['never_covered'])
            for k,n in zip(('unigram','bigram','trigram'),r['best_exposure']):
                c[k+'_seen'] += int(n>0)
                c[k+'_10'] += int(n>=10)
                c[k+'_100'] += int(n>=100)
        return dict(c)
    out = dict(all=count(rows),zero=count([r for r in rows if not r['first']]))
    for key in ('unanimous_miss','never_covered','focus','high','han','novel'):
        out[key] = count([r for r in rows if r[key]])
    for k,field in enumerate(('unigram','bigram','trigram')):
        for lo,hi in ((0,1),(1,10),(10,100),(100,2**30)):
            out[field+'_'+str(lo)] = count([r for r in rows if lo<=r['best_exposure'][k]<hi])
    return out


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('names',nargs='+')
    p.add_argument('--out',type=Path)
    opt=p.parse_args()
    rows,models=collect(opt.names)
    groups=summarize(rows)
    if opt.out:
        write(opt.out,dict(driver=sha(Path(__file__)),models=models,order=['incoai',*opt.names],
                           groups=groups,row_digest=digest(rows),rows=rows))
    fields=['positions','first','recovered_by_any','unanimous_miss','never_covered','always_covered',
            'any_unary','high','han','novel','unigram_seen','bigram_seen','trigram_seen']
    print(fields)
    for name,c in groups.items():
        print(name,*[c.get(k,0) for k in fields])
