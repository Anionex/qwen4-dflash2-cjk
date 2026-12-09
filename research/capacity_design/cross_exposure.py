"""Count first-slot supervision for later bilingual diagnostic errors without disclosing text."""
from collections import Counter
from pathlib import Path
import numpy as np

from analyze_cross_followup import HOME, X, LOCKED, DEST, HERE, checked, read, sha, dumps, pin, load_runs
from analyze_factor import D, digest
from shared_errors import records, aligned, exposure
from online import token_hash
from verification_time import interval


def source_sequences(name):
    result = aligned(HOME.parent / 'c' / name)
    assert result
    return result


def gather(rows):
    seq = source_sequences('fresh01')
    more = source_sequences('more01')
    assert seq.keys().isdisjoint(more)
    seq.update(more)
    for group in ('stage2640-all', 'answers1200'):
        folder = D.parent / group
        for r in records(folder / 'train.jsonl', read(folder / 'stage.json')['train']['hash']):
            question, reply = seq[r['id']]
            assert len(question) == r['prompt_tokens'] and token_hash(question + reply) == r['input_sha256']
    pilot = aligned(HOME / 'cross96')
    assert seq.keys().isdisjoint(pilot)
    transitions, cells = [], []
    for r in rows:
        prompt, reply = pilot[r['id']]
        assert len(prompt) == r['prompt_tokens'] and len(reply) == r['tokens']
        seen = set(prompt)
        j = 0
        for slot, i in enumerate(r['offsets']):
            seen.update(reply[j:i+1])
            j = i + 1
            target = reply[i + 1]
            transitions.append((reply[i - 1] if i else prompt[-1], reply[i], target))
            new = target not in seen
            high = r['prob'][slot] >= .9
            assert bool(r['focus'][slot]) == bool(new and high and r['han'][slot])
            cells.append((r['scene'] - 1, r['response'] if r['response'] == r['requested'] else 'off',
                          high, new, bool(r['focus'][slot])))
    info = read(DEST / 'exports/Tiled9600/origin.json')
    assert info['tag'] == 'full9600-tile' and info['step'] == 9600
    assert info['schedule'] == digest(read(D / info['tag'] / 'schedule.json'))
    counts = exposure(info, seq, set(transitions))
    return np.array([counts[t] for t in transitions]), cells, info['schedule']


def report(mask, scenes, arrays, weights):
    def totals(v):
        return np.bincount(scenes[mask], weights=v, minlength=96)
    den = weights @ totals(np.ones(mask.sum()))
    good = den > 0
    values = {}
    combined = {}
    for name in ('original', 'incoai', 'Tiled9600'):
        x = arrays[name][mask]
        counts = dict(hit=x[:, 0] > 0, covered=x[:, 2] > 0, absent_and_rank_beyond_128=(x[:, 2] == 0) & (x[:, 6] > 128),
                      absent_and_rank_beyond_1024=(x[:, 2] == 0) & (x[:, 6] > 1024))
        rates = {k: (weights[good] @ totals(v)) / den[good] for k, v in counts.items()}
        values[name] = rates
        combined[name] = {k: int(v.sum()) for k, v in counts.items()}
    changes = {k: interval(100 * (values['Tiled9600'][k] - values['original'][k]))
               for k in ('hit', 'covered')}
    return dict(starts=int(mask.sum()), scenes=int(len(set(scenes[mask]))), counts=combined, change_pp=changes,
                valid_resamples=int(good.sum()) - 1)


def main():
    checked(X / 'layout.json', LOCKED)
    counts, cells, schedule = gather(read(X / 'layout.json')['rows'])
    modes = read(DEST / 'expanded-validation/measurements.json')['modes']
    arrays, receipt = load_runs(HOME / 'cross-final01', modes)
    assert receipt == read(DEST / 'cross-followup.json')['receipt']
    scenes, lang, high, new, focus = map(np.asarray, zip(*cells))
    assert focus.sum() >= 4367 and counts.shape == (31904, 3)
    assert (counts[:, :-1] >= counts[:, 1:]).all()
    freq = np.vstack([np.ones(96), np.random.default_rng(20261209).multinomial(96, np.ones(96) / 96, 5000)])
    word, pair, triple = counts.T
    groups = {}
    for label, mask in dict(zh=lang == 'zh', en=lang == 'en', zh_new_p90=(lang == 'zh') & high & new,
                            en_new_p90=(lang == 'en') & high & new, focus=(lang == 'zh') & focus).items():
        outcomes = {}
        for bucket, sub in dict(all=np.ones(len(word), bool), unseen=word == 0, once_to_nine=(word > 0) & (word < 10),
                                ten_to_99=(word >= 10) & (word < 100), hundred_up=word >= 100,
                                pair_unseen=pair == 0, pair_seen=pair > 0, triple_seen=triple > 0).items():
            if (mask & sub).sum() >= 10:
                outcomes[bucket] = report(mask & sub, scenes, arrays, freq)
        groups[label] = outcomes
        one = outcomes['all']
        print(label, one['starts'], 'unseen pair', outcomes['pair_unseen']['starts'],
              'Tiled9600', list(one['counts']['Tiled9600'].values()))
    assert groups['focus']['all']['starts'] == 4367
    pin(DEST / 'cross-exposure.json', dumps(dict(driver=sha(Path(__file__)), schedule=schedule, groups=groups,
        source=sha(DEST / 'cross-followup.json'), count_code=sha(HERE / 'shared_errors.py'),
        scope='Teacher target at the first proposal slot in 921,600 actual training anchors. '
              'Other slots and pretraining excluded. Ties use strict greater-than rank. Descriptive stratification.')))


if __name__ == '__main__':
    main()
