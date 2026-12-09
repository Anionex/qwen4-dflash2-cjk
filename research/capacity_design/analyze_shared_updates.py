"""Compare common update directions and measure overlap on complete validation paths."""
from pathlib import Path
import argparse
import math

import numpy as np

from analyze_factor import D, comparison, digest
from analyze_micro import DEST, HERE, read, sha
from complement import best_path, calls, prefix_lengths
from matched_readout import untrained
from online import pin, dumps, locked_draft
from verification_time import interval


METHODS = ['tile_control', 'middle', 'common', 'agreement', 'common_150', 'tile_150', 'other_delta']


def compare(tiled, original, candidate):
    out = {}
    for group, use in dict(zh=lambda r: r['response'] == 'zh',
                           short=lambda r: r['response'] == 'zh' and r['bucket'] == 'short',
                           long=lambda r: r['response'] == 'zh' and r['bucket'] != 'short').items():
        out[group] = comparison(tiled, candidate, use)[0]
    for lang in ('ja', 'ko', 'en', 'code'):
        out[lang] = comparison(original, candidate, lambda r: r['lang'] == lang)[0]
    assert out['zh']['counts']['ref_calls'] == 5346 and out['short']['counts']['ref_calls'] == 4988
    return out


def passes(scores):
    keep = [scores[k]['counts'] for k in ('ja', 'ko', 'en', 'code')]
    return (scores['zh']['counts']['calls'] * 102 <= 5346 * 100
            and scores['short']['counts']['calls'] <= 4988
            and all(v['calls'] * 100 <= v['ref_calls'] * 101 for v in keep))


def overlap(docs):
    labels = list(docs)
    rows = []
    for group in zip(*(docs[k]['rows'] for k in labels), strict=True):
        first = group[0]
        assert all((r['id'], r['response'], r['offsets']) ==
                   (first['id'], first['response'], first['offsets']) for r in group)
        if first['response'] != 'zh':
            continue
        a = np.stack([prefix_lengths(r) for r in group])
        counts = [calls(v) for v in a]
        assert counts == [r['counts']['checks'] for r in group]
        rows.append([counts[0], counts[1], min(counts[1:]), best_path(a[1:3]), best_path(a[1:])])
    n = len(rows)
    rng = np.random.default_rng(20261209)
    assert n == 69 and labels[:3] == ['original', 'tile_control', 'radix']
    x = np.vstack([np.ones(n), rng.multinomial(n, np.ones(n) / n, size=5000)]) @ np.array(rows)
    assert x[0, :2].tolist() == [5625, 5346]
    assert (x[:, 4] <= x[:, 2:4].min(1)).all()
    names = ['original', 'tile_control', 'best_per_answer', 'both_initializations_per_anchor',
             'all_variants_per_anchor']
    return dict(names=labels, method='Uses future reference tokens to choose whole blocks, no timing.',
                alternatives={k: dict(checks=int(x[0, j]), pct_vs_original=interval(100 * (x[:, 0] / x[:, j] - 1)),
                                      pct_vs_tile=interval(100 * (x[:, 1] / x[:, j] - 1))) for j, k in enumerate(names)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--path', type=Path, default=D.parent / 'shared-updates01')
    root = parser.parse_args().path
    spec = read(root / 'protocol.json')
    assert spec['writer'] == sha(HERE / 'shared_updates.py') and spec['methods'] == METHODS
    assert spec['starts'] == [locked_draft(k)[1] for k in ('incoai', 'original')]
    for k, h in spec['references'].items():
        assert sha(HERE / k) == h
    angles = {}
    vectors = spec['groups'].copy()
    vectors['all'] = np.sum(list(vectors.values()), axis=0).tolist()
    for group, (n, x, y, xy, same, either) in vectors.items():
        assert 0 < same <= either <= n and xy * xy <= x * y
        angles[group] = dict(cosine=xy / math.sqrt(x * y), changed_either=int(either),
                             same_sign=int(same), same_fraction=same / either)
    assert vectors['all'][0] == 395158784
    folder = [D / ('full9600-' + key) for key in ('tile', 'radix')]
    specs = [read(d / 'protocol.json') for d in folder]
    assert spec['training'] == [digest(s) for s in specs]
    assert all(spec['schedule'] == s['schedule']['sha256'] and s['bank_receipt']['valid'] == spec['bank']
               for s in specs)
    original = untrained('full9600-radix', 'original', specs[1])
    trained = [read(d / 'evaluation/B-9600-dev.json') for d in folder]
    for j, v in enumerate(trained):
        assert v['sha256'] == digest(v['rows']) and v['checkpoint'] == spec['trained'][j]
        assert v['protocol'] == spec['training'][j] and v['cohort'] == 'dev'
    tile, radix = trained
    docs = dict(original=original, tile_control=tile, radix=radix)
    scores = {}
    for name in METHODS:
        v = read(root / (name + '.json'))
        assert v['sha256'] == digest(v['rows']) and v['driver'] == sha(HERE / 'factor_eval.py')
        assert v['protocol'] == digest(spec) and v['independent_walk'] and v['cohort'] == 'dev'
        assert v['method'] == name and v['ids'] == tile['ids'] and len(v['rows']) == 120
        if name == 'tile_control':
            assert v['rows'] == tile['rows']
        docs[name] = v
        scores[name] = compare(tile, original, v)
    eligible = [k for k in METHODS if passes(scores[k])]
    best = min(eligible, key=lambda k: scores[k]['zh']['counts']['calls'], default=None)
    ideal = overlap(docs)
    print('cosines', {k: round(v['cosine'], 4) for k, v in angles.items()})
    print('ideal paths', {k: v['checks'] for k, v in ideal['alternatives'].items()})
    for k, v in scores.items():
        print(k, v['zh']['counts']['calls'], v['short']['counts']['calls'], np.round(v['zh']['al_percent'], 3))
    print('qualified', best)
    pin(DEST / 'shared-updates.json', dumps(dict(protocol=spec, driver=sha(Path(__file__)), angles=angles,
        scores=scores, eligible=eligible, selected=best, oracle=ideal,
        inputs={k: v['sha256'] for k, v in docs.items()})))


if __name__ == '__main__':
    main()
