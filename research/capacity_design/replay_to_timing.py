"""Connect offline validation and end-to-end timing through a shared prompt cohort."""
from pathlib import Path
import argparse
import json
import numpy as np

from analyze_micro import DEST, HERE, checked, read, sha
from analyze_factor import D, digest, expand, evaluate_trace
from online import read as load_panel, dumps, pin
from timing_factors import measure
from verification_time import interval


def traces(name, manifest, prompts):
    if name in ('incoai', 'original'):
        tag, mark = ('full9600-tile', 'base') if name == 'incoai' else ('full9600-radix', 'original')
        canonical = manifest['draft_sha256']
    else:
        folder = DEST / 'exports' / name
        origin = read(folder / 'origin.json')
        assert read(folder / 'roundtrip.json')['export_sha256'] == manifest['draft_sha256']
        tag, mark, canonical = origin['tag'], 'B-' + str(origin['step']), origin['canonical']
    folder = D / tag
    spec = read(folder / 'protocol.json')
    data = read(folder / 'evaluation' / (mark + '-dev.json'))
    assert digest(spec) == data['protocol'] and data['checkpoint'] == canonical
    assert data['driver'] == sha(HERE / 'factor_eval.py') and data['independent_walk']
    assert data['cohort'] == 'dev' and digest(data['rows']) == data['sha256']
    assert data['bank']['valid']['hash'] == sha(prompts)
    if name not in ('incoai', 'original'):
        assert origin['validation'] == data['sha256'] and origin['protocol'] == data['protocol']
    q = {}
    for row in data['rows']:
        if row['response'] != 'zh':
            continue
        a = expand(row)
        capped = evaluate_trace(dict(row, tokens=a['n'], prompt_tokens=1), 128)
        q[row['id']] = [a['n'], a['calls'], capped['tokens'], capped['verifies']]
    assert len(q) == 69
    return q, data['sha256']


def replay(mask, ids):
    n = len(ids)
    counts = np.vstack((np.ones(n), np.random.default_rng(20261209).multinomial(n, np.full(n, 1 / n), size=5000)))
    ref = counts @ np.array([mask['original'][i] for i in ids])
    records = {}
    for name, trace in mask.items():
        a = counts @ np.array([trace[i] for i in ids])
        assert np.array_equal(a[:, ::2], ref[:, ::2])
        full, cap = (ref[:, 1::2] / a[:, 1::2]).T
        records[name] = dict(totals=a[0].astype(int).tolist(),
                             full_pct=interval(100 * (full - 1)), cap128_pct=interval(100 * (cap - 1)))
    return records


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--panel', type=Path, default=DEST / 'expanded-validation')
    args = p.parse_args()
    info, runs = load_panel(args.panel)
    prompts = D.parent / 'stage2640-all/valid.jsonl'
    meta = {r['id']: r for r in map(json.loads, prompts.read_text().splitlines())}
    assert len(meta) == 120
    mask, hashes = {}, {}
    for name, result in info.items():
        mask[name], hashes[name] = traces(name, result['manifest'], prompts)
    ids = sorted(mask['original'])
    assert all(sorted(v) == ids for v in mask.values())
    for key in ids:
        for run in runs.values():
            for trial in (0, 1):
                r = run[key, trial]
                assert r['prompt_sha256'] == meta[key]['prompt_sha256']
                assert r['input_tokens'] == meta[key]['prompt_tokens']
    actual = [key for key in ids if all(run[key, t]['answer'] == 'zh' and run[key, t]['marker'] == 'no_marker'
                                      for run in runs.values() for t in (0, 1))]
    equal = [key for key in actual if mask['original'][key][2] == 128 and
             all(run[key, t]['n'] == 128 for run in runs.values() for t in (0, 1))]
    groups = dict(shared=ids, actual=actual, equal_128=equal)
    for length, pred in [('short', lambda n: n <= 4096), ('long', lambda n: n > 4096)]:
        groups[length] = [key for key in ids if pred(meta[key]['prompt_tokens'] + 128)]
    out = {}
    for group, subset in groups.items():
        v = measure(runs, subset)
        sim = replay(mask, subset)
        out[group] = dict(timing=v, replay=sim)
        for mode, r in sim.items():
            if mode not in ('original', 'incoai'):
                a = v['modes'][mode]['pct_vs_original']
                print(group, len(subset), mode, np.round([r['full_pct'][0], r['cap128_pct'][0],
                      a['output_per_check'][0], a['amortized_ms'][0], a['tps'][0]], 3))
    pin(args.panel / 'replay-to-timing.json', dumps(dict(groups=out, traces=mask, row_digests=hashes,
        driver=sha(Path(__file__)), accounting=sha(HERE / 'timing_factors.py'), source=sha(args.panel / 'trials.jsonl'),
        prompt_index=sha(prompts), replay_columns=['tokens', 'checks', 'tokens capped at 128', 'checks capped at 128'],
        interpretation='Identical prompt token hashes. Capped fixed-stream replay and online generation can follow '
                       'different teacher continuations. Amortized time includes prefill and transport.')))


if __name__ == '__main__':
    main()
