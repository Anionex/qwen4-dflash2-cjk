"""Audit identical update visits and compare two placements of contiguous windows."""
import argparse
from pathlib import Path

import numpy as np
from analyze_micro import DEST, HERE, read, sha, write
from analyze_factor import D, comparison, digest
from compare_objectives import exposure


def arm(tag):
    folder = D / tag
    spec = read(folder / 'protocol.json')
    final = read(folder / 'B/final.json')
    assert final['log'] == sha(folder / 'B/progress.jsonl')
    assert final['identity'] == digest(spec)
    plan = read(folder / 'schedule.json')
    assert digest(plan) == spec['schedule']['sha256'] == final['schedule']
    visits = [[{k: x for k, x in v.items() if k not in ('slots', 'prediction_slots', 'anchors')}
               | dict(n=len(v['anchors'])) for v in group] for group in plan]
    def get(step, phase):
        row, = [v for v in final['checkpoints'] if v['step'] == step]
        data = read(folder / 'evaluation' / f'B-{step}-{phase}.json')
        assert data['protocol'] == final['identity'] and data['driver'] == sha(HERE/'factor_eval.py')
        assert data['checkpoint'] == row['sha256'] and data['sha256'] == digest(data['rows'])
        assert data['cohort'] == phase and data['independent_walk']
        return data, row['gpu_s']
    return spec, digest(visits), get


def run(right):
    b, y, current = arm(right)
    left = b['match']
    a, x, original = arm(left)
    assert b['matched'] == digest(a) and x == y == b['identical_visits']
    assert all(a[k] == b[k] for k in ('cal', 'width', 'lr', 'seed', 'batch', 'steps', 'terms', 'bank_receipt'))
    assert a['schedule']['anchors'] == b['schedule']['anchors']
    assert all(b['code'][k] == v for k, v in a['code'].items())
    details = {name: exposure(name) for name in (left, right)}
    results = {}
    for step in b['checkpoints']:
        count = details[right][step]
        assert b['distinct'][str(step)] == dict(anchors=count['unique_anchors'], targets=count['unique_supervised'])
        comparisons = {}
        for phase in ('dev', 'training'):
            old, u = original(step, phase)
            new, v = current(step, phase)
            assert old['ids'] == new['ids']
            groups = {'actual_zh': lambda r: r['response'] == 'zh', 'all': lambda r: True}
            if phase == 'dev':
                for lang in ('zh','ja','ko','en','code'):
                    groups[lang] = lambda r, l=lang: r['lang'] == l
            comparisons[phase] = {k: comparison(old, new, f)[0] for k, f in groups.items()}
        results[step] = dict(comparisons, gpu_s=[u, v])
        print(step, [details[t][step]['unique_anchors'] for t in (left, right)],
              np.round(comparisons['dev']['actual_zh']['al_percent'], 3),
              np.round(comparisons['training']['actual_zh']['al_percent'], 3))
    write(DEST/(right+'-contrast.json'), dict(original=left, alternative=right, visits=x,
          exposure=details, results=results, driver=sha(Path(__file__)), pairing=sha(HERE/'analyze_factor.py')))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('tag', nargs='?', default='coverage6400-03')
    run(p.parse_args().tag)
