"""Compare improvements on matched teacher states. Never rank candidates here."""
import argparse
import json
from pathlib import Path

import numpy as np

from analyze_micro import HERE, DEST, checked, read, sha
from analyze_paired import CELLS, LOCKED, HOME, X, load
from online import dumps, pin


def records(path):
    with path.open() as handle:
        return [json.loads(line) for line in handle]


def separation(rows):
    path = HOME / 'cross96/qa.jsonl'
    checked(path, '25f4eb3edbee078204c73b49186c767e56e2e88fcfa0aa16898d95b5d3450fb9')
    source = records(path)
    assert {r['id'] for r in rows} == {r['id'] for r in source}
    proof = {}
    for tag in ['stage2640-all', 'answers400', 'answers1200']:
        folder = HOME.parent / 'c' / tag
        index = folder / 'train.jsonl'
        stage = read(folder / 'stage.json')['train']
        checked(index, stage['hash'])
        train = records(index)
        assert len(train) == stage['rows']
        collisions = {}
        for field in ['id', 'prompt_sha256', 'input_sha256']:
            known = {r[field] for r in train}
            collisions[field] = sum(r[field] in known for r in source)
        assert not any(collisions.values())
        proof[tag] = dict(rows=len(train), sha256=sha(index), collisions=collisions)
    return dict(qa=sha(path), train=proof)


def layout(rows):
    assert len(rows) == 768 and {d['scene'] for d in rows} == set(range(1, 97))
    def expand(k):
        return np.repeat([r[k] for r in rows], [len(r['offsets']) for r in rows])
    scene = expand('scene') - 1
    ok = expand('requested') == expand('response')
    zh = ok & (expand('response') == 'zh')
    en = ok & (expand('response') == 'en')
    focus = zh & np.concatenate([d['focus'] for d in rows]).astype(bool)
    two = np.concatenate([np.array(d['offsets']) + 2 < d['tokens'] for d in rows])
    cells = np.array([CELLS.index(r['question'] + '-' + r['task']) for r in rows for _ in r['offsets']])
    assert np.bincount(cells[focus]).tolist() == [156, 694, 1614, 1903]
    assert len(scene) == 31904 and zh.sum() == 16583
    groups = dict(zh=zh, en=en, new_han_p90=focus, other_zh=zh & ~focus)
    for lang, mask in [('zh', zh), ('en', en)]:
        for k, name in enumerate(CELLS):
            groups[lang + '/' + name] = mask & (cells == k)
    return scene, two, groups


def load_runs(path, modes):
    receipt = read(path / 'complete.json')
    assert receipt['layout'] == LOCKED and set(receipt['checks']) == set(modes)
    checked(HERE / 'cross_followup.py', receipt['driver'])
    old, meta = load('base')
    assert meta['raw'] == receipt['base']
    arrays = {}
    for mode, entry in modes.items():
        cfg = read(path / (mode + '.json'))
        info = cfg['config']
        manifest = entry['manifest']
        assert info['weights'] == manifest['draft_sha256']
        assert info['config_sha256'] == manifest['draft_config_sha256']
        assert info['teacher'] == manifest['target']
        assert info['layout'] == LOCKED and info['driver'] == receipt['driver']
        f = path / (mode + '.npz')
        checked(f, receipt['checks'][mode])
        assert cfg['sha'] == receipt['checks'][mode]
        a = np.load(f)['values']
        assert a.shape == (31904, 8) and np.isfinite(a).all() and (a[:, 4] == 1).all()
        assert np.max(abs(a[:, 3] - old[:, 3])) < 3e-5
        assert (a[:, 0] >= 0).all() and (a[:, 0] <= 7).all()
        assert not np.any((a[:, 0] > 0) & (a[:, 2] == 0))
        arrays[mode] = a.astype(float)
    assert (old != arrays['incoai']).sum(0).tolist() == receipt['baseline_changes']
    return arrays, receipt


def interval(x):
    return [float(x[0]), *np.quantile(x[1:], [.025, .975]).tolist()]


def metrics(arrays, subset, two, scenes, draws):
    cluster = scenes[subset]
    def total(v):
        return np.bincount(cluster, weights=v, minlength=96)
    den = draws @ total(np.ones(len(cluster)))
    den2 = draws @ total(two[subset])
    assert np.all(den2 > 0)
    values, out = {}, {}
    for name, full in arrays.items():
        a = full[subset]
        two_hits = (a[:, 0] >= 2)
        assert not (two_hits & ~two[subset]).any()
        z = dict(kl=a[:, 5], coverage=a[:, 2], raw=a[:, 1], hit=a[:, 0] > 0,
                 hit2=two_hits, accepted=a[:, 0], rank_miss=(a[:, 2] == 1) & (a[:, 0] == 0))
        values[name] = {k: (draws @ total(v)) / (den2 if k == 'hit2' else den) for k, v in z.items()}
        out[name] = dict(levels={k: float(v[0]) for k, v in values[name].items()})
    for name, s in values.items():
        hit = arrays[name][subset, 0] > 0
        for ref in ('original', 'incoai'):
            if name == ref:
                continue
            base_hit = arrays[ref][subset, 0] > 0
            out[name]['vs_' + ref] = dict(gains=int((hit & ~base_hit).sum()),
                losses=int((~hit & base_hit).sum()),
                difference={k: interval(v - values[ref][k]) for k, v in s.items()})
    return dict(starts=int(den[0]), two_available=int(den2[0]), scenes=int(len(set(cluster))),
                modes=out), values


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--path', type=Path, default=HOME / 'cross-final01')
    p.add_argument('--panel', type=Path, default=DEST / 'expanded-validation')
    args = p.parse_args()
    checked(X / 'layout.json', LOCKED)
    spec = read(X / 'layout.json')
    checked(HERE / 'cross_metrics.py', spec['script'])
    rows = spec['rows']
    scene, two, groups = layout(rows)
    audit = separation(rows)
    modes = read(args.panel / 'measurements.json')['modes']
    arrays, receipt = load_runs(args.path, modes)
    rng = np.random.default_rng(12092026)
    draws = np.vstack((np.ones(96), rng.multinomial(96, np.ones(96) / 96, size=5000)))
    results, languages = {}, {}
    for g, mask in groups.items():
        results[g], data = metrics(arrays, mask, two, scene, draws)
        if g in ('zh', 'en'):
            languages[g] = data
        if g in ('zh', 'en', 'new_han_p90'):
            for name, a in data.items():
                print(g, name, 'hit, coverage, KL, accepted',
                      np.round([a[k][0] for k in ('hit', 'coverage', 'kl', 'accepted')], 5),
                      'hit change (pp)', np.round(100 * np.array(interval(a['hit'] - data['original']['hit'])), 3))
    # The exact same draw of 96 scenes is used in both language arms.
    difference = {}
    for name in arrays:
        def gap(m):
            return languages['en'][m]['hit'] - languages['zh'][m]['hit']
        difference[name] = dict(en_minus_zh=interval(gap(name)),
            reduction_vs_original=interval(gap('original') - gap(name)))
    native = np.concatenate([r['ref_accept'] for r in rows])
    report = dict(receipt=receipt, driver=sha(Path(__file__)), separation=audit, groups=results,
                  draws=5000, unit='scene', requested_matches_observed=sum(d['requested'] == d['response'] for d in rows),
                  measured_vs_replay_mismatches=int((native != arrays['incoai'][:, 0]).sum()),
                  paired_hit_gap=difference, metric='fixed starts from IncoAI, not independent walks or TPS')
    pin(DEST / 'cross-followup.json', dumps(report))


if __name__ == '__main__':
    main()
