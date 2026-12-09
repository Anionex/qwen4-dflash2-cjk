"""Bind validation records, SpecForge checkpoints, exports and the independent seal."""
import argparse
import json
import hashlib
from pathlib import Path
from online import ROOT, LOCK, read, load, sha, pin, ranking, compare_decisions

BASE = ROOT/'evidence/capacity'
PANEL = BASE/'final-validation'
ORIGINS = BASE/'exports'
PLAN = {
    'Window4800': ('window6400-01', 4800),
    'Context1600': ('mixed400-C', 1600),
    'Rate6400': ('window6400-03', 6400),
    'FullContext': ('mixed1200-C', None),
    'FullShort': ('mixed1200-B', None),
    'Coverage': ('coverage6400-03', 4800),
    'CycleContext': ('cycle1200-C', None),
}


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def checkpoint(tag, step):
    study = load(BASE/(tag+'.json'))
    p = study['protocol']
    assert p['tag'] == tag and p['arms'] == ['B']
    if step is None:
        assert p['checkpoints'] == [800, 1600, 3200, 4800]
        # Every checkpoint sees the same teacher responses. Their token count is fixed.
        def key(s):
            m = study['results'][f'B-{s}']['changes']['actual_zh']['counts']
            assert m['rows'] == 69
            return m['calls'], s
        step = min(p['checkpoints'], key=key)
    chosen = study['results'][f'B-{step}']
    assert chosen['stats']['step'] == step and chosen['stats']['sha256'] == chosen['weights']
    return dict(tag=tag, arm='B', step=step, base=LOCK['incoai']['revision'],
                target=LOCK['teacher']['revision'], canonical=chosen['weights'], protocol=digest(p),
                schedule=p['schedule']['sha256'], validation=chosen['row_digest'],
                driver=sha(Path(__file__).with_name('export_candidate.py')))


def inspect(name, source=None):
    expected = checkpoint(*PLAN[name])
    where = (source if source else ORIGINS)/name
    assert load(where/'origin.json') == expected, name
    record = load(where/'roundtrip.json')
    assert record['bitwise_equal'] is True and record['config_differences'] == {}
    assert record['elements'] == 395158784 and record['tensors'] == 81
    if source:
        assert sha(where/'serving/model.safetensors') == record['export_sha256']
        for path in ('origin.json', 'roundtrip.json', 'serving/config.json'):
            pin(ORIGINS/name/path, (where/path).read_bytes())
    return expected, record['export_sha256'], sha(where/'serving/config.json')


def check(release):
    sources, runs = read(PANEL)
    assert set(sources) == set(PLAN) | {'incoai','original'}
    proof = PANEL/'decision.json'
    d = ranking(sources, runs, list(PLAN), 2000, protect=True)
    changes = compare_decisions(d, load(proof))
    for name, stats in d['candidates'].items():
        identity, weight, conf = inspect(name)
        assert (weight,conf) == (stats['weights'],stats['config'])
    name = d['winner']
    identity, weight, conf = inspect(name)
    if release:
        dest = BASE.parent/'release'
        lock = load(dest/'candidate.lock.json')
        receipt = load(dest/'freeze.json')
        assert lock['panel'] == 'independent' and lock['step'] == identity['step']
        assert lock['validation_selection']['sha256'] == sha(proof)
        assert receipt['lock_sha256'] == sha(dest/'candidate.lock.json')
        assert lock['candidate_sha256'] == receipt['candidate_sha256'] == weight
        assert lock['config_sha256'] == receipt['config_sha256'] == conf
        assert lock['validation_selection']['roundtrip_sha256'] == sha(ORIGINS/name/'roundtrip.json')
    print(json.dumps(dict(winner=name, step=identity['step'], sha256=weight, release=release,
                          guard=d['guard'], aggregate_roundoff=changes), indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--recommend', choices=PLAN)
    p.add_argument('--record', nargs='+', choices=PLAN)
    p.add_argument('--source', type=Path, default=ROOT/'.run/analysis/capacity-v1/c/exports')
    p.add_argument('--release', action='store_true')
    a = p.parse_args()
    if a.recommend:
        print(checkpoint(*PLAN[a.recommend])['step'])
    elif a.record:
        for label in a.record:
            print(label, inspect(label, a.source)[1])
    else:
        check(a.release)
