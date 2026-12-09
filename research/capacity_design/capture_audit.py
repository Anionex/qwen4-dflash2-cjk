"""Reconstruct the extra intake or audit private raw outputs and publish safe counts."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from online import ROOT, LOCK, sha, token_hash, pin

EVIDENCE = ROOT/'evidence/continuation'


def load(p):
    return json.loads(p.read_bytes())


def rows(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def reconstruct(training, outfile):
    spec = load(ROOT/'data/independent-acceptance.json')['available_for_training']
    assert sha(training) == spec['sha256']
    pool = {v['id']: v for v in rows(training)}
    assert len(pool) == spec['rows']
    ids = EVIDENCE/'more1200-ids.json'
    assert sha(ids) == 'c2294a05d03fd027e45cd4558c56627e4515dae5093b9e3d295fe1f67ebf2da7'
    order = load(ids)
    assert len(set(order)) == len(order) == 1200
    ordered = [pool[x] for x in order]
    for start in range(0, 1200, 10):
        assert Counter(v['lang'] for v in ordered[start:start+10]) == dict(zh=6, en=1, ja=1, ko=1, code=1)
    data = ''.join(json.dumps(row, ensure_ascii=False, separators=(',', ':'))+'\n' for row in ordered).encode()
    assert hashlib.sha256(data).hexdigest() == '306d8c0e58c8987457e573daf7e8ed3d526a3de172d9eaea191664c8ee263f19'
    pin(outfile, data)
    print('Verified 1,200 training-only prompts', sha(outfile))


def audit(root):
    seen = set()
    prefixes = set()
    captures = {}
    for name, expected, n, cap in [('fresh01','train',2640,192), ('more01','train',1200,512),
                                   ('valid01','reserve_validation',120,192)]:
        folder = root/name
        meta = load(folder/'recipe.json')
        d = meta['fields']
        summary = load(folder/'summary.json')
        assert hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest() == summary['recipe'] == meta['sha256']
        assert summary['usable'] == summary['rows'] == len(d['plan']) == n
        assert d['split'] == expected and d['teacher'] == LOCK['teacher']['revision']
        assert d['tap_ids'] == [19,23,27,31,35] and d['draft_revision'] == LOCK['incoai']['revision']
        assert d['sampling']['max_new_tokens'] == cap and d['sampling']['temperature'] == 0
        assert d['engine']['context_length'] == 32768 and d['engine']['chunked_prefill_size'] == -1
        for k, h in summary['sha256'].items():
            assert sha(folder/(k+'.jsonl')) == h
        langs, sources = Counter(), Counter()
        counts = Counter()
        ids = []
        pairs = zip(d['plan'], *(rows(folder/(f+'.jsonl')) for f in ('responses','qa','aligned','features')), strict=True)
        for (ident, prefix), r, q, aligned, f in pairs:
            assert all(z['id'] == ident for z in (r,q,aligned,f))
            assert ident not in seen and prefix not in prefixes
            seen.add(ident)
            prefixes.add(prefix)
            assert r['teacher_revision'] == d['teacher']
            assert token_hash(r['prompt_ids']) == q['prompt_sha256'] == prefix
            assert token_hash(r['output_ids']) == q['output_sha256'] == aligned['raw_output_sha256']
            assert len(r['output_ids']) == q['output_tokens'] <= cap
            kept = r['output_ids'][:q['kept']]
            assert kept == aligned['output_ids'] and q['kept'] == f['assistant_tokens']
            assert token_hash(r['prompt_ids'] + kept) == q['input_sha256'] == f['input_sha256']
            assert q['recipe'] == f['recipe'] == summary['recipe']
            langs[f"{r['lang']}->{q['response_lang']}"] += 1
            sources[r['source']] += 1
            counts.update(output_tokens=q['output_tokens'], assistant_tokens=len(kept), verified_blocks=len(q['steps']))
            ids.append([ident, prefix, q['output_sha256'], q['input_sha256']])
        assert all(summary[k] == v for k,v in counts.items())
        captures[name] = dict(summary=summary, requested_observed=langs, sources=sources,
                              fields={k: v for k,v in d.items() if k in ('split','teacher','draft','draft_revision',
                                      'tap_ids','sampling','prompts_sha256','writers','live_head')},
                              ids_and_hashes=ids)
        print(name, counts, langs)
    stages = {}
    for name in ('stage2400','stage2640-all','answers400','answers1200'):
        spec = load(root/name/'stage.json')
        assert spec['train']['recipe'] == captures['more01' if name.startswith('answers') else 'fresh01']['summary']['recipe']
        assert spec['valid']['recipe'] == captures['valid01']['summary']['recipe']
        for k in ('train','valid'):
            assert spec[k]['hash'] == sha(root/name/(k+'.jsonl'))
        stages[name] = spec
    data = dict(captures=captures, stages=stages, driver=sha(Path(__file__)))
    blob = (json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2)+'\n').encode()
    assert b'/Users/' not in blob and b'/root/' not in blob
    pin(EVIDENCE/'capture-audit.json', blob)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--training', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--audit', type=Path)
    a = parser.parse_args()
    if a.training:
        assert a.out
        reconstruct(a.training, a.out)
    if a.audit:
        audit(a.audit)
    assert a.training or a.audit
