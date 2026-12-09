"""Exact accounting for per-request throughput, including prefill and stopping costs."""
import argparse
from pathlib import Path
import numpy as np

from online import read, sha, pin, dumps
from verification_time import interval


def factors(totals):
    n, checks, elapsed_ns = totals.T
    if not np.all(totals > 0):
        raise ValueError('each pooled sample needs tokens, verifications and time')
    pieces = n / checks
    cost = elapsed_ns / (checks * 1e6)
    rate = n * 1e9 / elapsed_ns
    np.testing.assert_allclose(rate, 1000 * pieces / cost, rtol=1e-13)
    return dict(output_per_check=pieces, amortized_ms=cost, tps=rate)


def measure(runs, ids, draws=5000):
    n = len(ids)
    assert n >= 2 and n == len(set(ids))
    rng = np.random.default_rng(20261209)
    boot = np.vstack((np.ones(n, dtype='i8'), rng.multinomial(n, np.full(n, 1 / n), size=draws)))
    scores, out = {}, {}
    for mode, run in runs.items():
        rows = np.array([[[run[i, t][field] for field in ('n', 'verify', 'elapsed_ns')]
                          for t in (0, 1)] for i in ids], dtype='i8')
        by_id = rows.sum(1)
        totals = boot @ by_id
        values = factors(totals.astype(float))
        scores[mode] = values
        out[mode] = dict(totals=totals[0].tolist(), values={k: interval(v) for k, v in values.items()})
    for mode, val in scores.items():
        for ref in ('original', 'incoai'):
            ratio = {k: a / scores[ref][k] for k, a in val.items()}
            np.testing.assert_allclose(ratio['tps'], ratio['output_per_check'] / ratio['amortized_ms'], rtol=1e-13)
            out[mode]['pct_vs_' + ref] = {k: interval(100 * (a - 1)) for k, a in ratio.items()}
    return dict(ids=ids, count=n, modes=out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('panel', type=Path)
    panel = p.parse_args().panel
    _, runs = read(panel)
    assert all({t for i, t in v} == {0, 1} for v in runs.values())
    zh = sorted({i for (i, t), r in runs['original'].items() if r['lang'] == 'zh'})
    common = [i for i in zh if all(v[i, t]['answer'] == 'zh' and v[i, t]['marker'] == 'no_marker'
                                  for v in runs.values() for t in (0, 1))]
    equal = [i for i in common if all(v[i, t]['n'] == 128 for v in runs.values() for t in (0, 1))]
    short = [i for i in equal if runs['original'][i, 0]['input_tokens'] + 128 <= 4096]
    long = [i for i in equal if i not in short]
    result = {}
    for group, ids in dict(zh=zh, actual=common, equal_128=equal, short_128=short, long_128=long).items():
        if len(ids) < 2:
            continue
        result[group] = measure(runs, ids)
        for mode, r in result[group]['modes'].items():
            if mode not in ('original', 'incoai'):
                print(group, len(ids), mode, 'output per check, ms per check, TPS change (%)',
                      np.round([a[0] for a in r['pct_vs_original'].values()], 3))
    pin(panel / 'timing-factors.json', dumps(dict(groups=result, driver=sha(Path(__file__)),
        source=sha(panel / 'trials.jsonl'), draws=5000, unit='paired prompt including both trials',
        totals=['output tokens', 'verifications', 'end-to-end nanoseconds'],
        interpretation='End-to-end time divided by checks includes prefill, client and stop costs. '
                       'It does not measure the latency of a verification kernel.')))


if __name__ == '__main__':
    main()
