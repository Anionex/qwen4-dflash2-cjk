"""Apply the original confidence standardization to identical live diagnostic starts."""
import sys
from pathlib import Path

import numpy as np

from analyze_cross_followup import HOME, X, LOCKED, DEST, HERE, checked, read, sha, dumps, pin, load_runs

sys.path.insert(0, str(HERE.parent / 'cross_language'))
import statistics_cross as stat


def main():
    checked(X / 'layout.json', LOCKED)
    rows = read(X / 'layout.json')['rows']
    panel = DEST / 'expanded-validation'
    arrays, receipt = load_runs(HOME / 'cross-final01', read(panel / 'measurements.json')['modes'])
    assert read(DEST / 'cross-followup.json')['receipt'] == receipt
    boot = stat.draws_for(rows, 5000)
    table = []
    for r in rows:
        for confidence in r['prob']:
            table.append(dict(scene=r['scene'], input_lang=r['question'], scenario=r['task'],
                              lang=r['requested'], observed=r['response'], pmax=float(confidence)))
    keep = np.array([x['lang'] == x['observed'] for x in table])
    assert len(table) == 31904 and keep.sum() == 31559
    positions = [v for v, ok in zip(table, keep) if ok]
    ref = arrays['original'][keep]
    results = {}
    for name, values in arrays.items():
        a = values[keep]
        assert np.max(np.abs(a[:, 3] - [r['pmax'] for r in positions])) < 3e-5
        data = [dict(r, hit=int(x[0] > 0), covered=int(x[2]), chosen_miss=int(x[2] and not x[0]),
                     delta=int(x[0] > 0) - int(y[0] > 0))
                for r, x, y in zip(positions, a, ref, strict=True)]
        effects = stat.compare(data, boot, ['hit', 'covered', 'chosen_miss', 'pmax', 'delta'])
        summary = {k: stat.standardize(data, boot, k) for k in ('pmax', 'fine')}
        gains = stat.standardize(data, boot, 'fine', 'delta')
        coverage = stat.standardize(data, boot, 'fine', 'covered')
        ranking = stat.standardize(data, boot, 'fine', 'chosen_miss')
        for k in ('raw', 'residual', 'composition', 'unsupported'):
            assert np.isclose(summary['fine'][k]['estimate'], coverage[k]['estimate'] - ranking[k]['estimate'])
        results[name] = dict(contrast=effects, by_teacher_confidence=summary, change_vs_original=gains,
                             coverage=coverage, covered_but_missed=ranking)
        print(name, 'gap, confidence mix, within-bin gap, coverage, ranking, common support')
        numbers = [summary['fine'][k] for k in ('raw', 'composition', 'residual')]
        print(np.round([100 * v['estimate'] for v in numbers + [coverage['residual']]] +
                       [-100 * ranking['residual']['estimate'], 100 * summary['fine']['support_zh']['estimate'],
                        100 * summary['fine']['support_en']['estimate']], 3))
    pin(DEST / 'cross-confidence.json', dumps(dict(driver=sha(Path(__file__)), models=results,
        method=sha(Path(stat.__file__)), inputs=sha(DEST / 'cross-followup.json'), scenes=96, draws=5000,
        description='Equal weight for each task and prompt language. English minus Chinese. '
        'Standardization is descriptive. Confidence alone does not identify causal effects.')))


if __name__ == '__main__':
    main()
