"""Audit actual reply languages and count Han output over full end-to-end request time."""
import argparse
from collections import Counter
from functools import lru_cache
from pathlib import Path
import sys

from bench import load, sha
from bench_report import completed, summarize
from common import ROOT, tokenizer
from chinese_speed import MODES
from data_audit import HAN, languages

sys.path.insert(0, str(ROOT / 'research/capacity_design'))
from han_throughput import paired
from online import dumps, pin


def observe(runs, tok):
    @lru_cache(maxsize=None)
    def count(token):
        return len(HAN.findall(tok.decode([token], skip_special_tokens=False)))

    requests = []
    breakdown = {}
    common = {key[0] for key, r in runs['original'].items() if r['lang'] == 'zh'}
    unmarked = set(common)
    for mode, data in runs.items():
        if data.keys() != runs['original'].keys():
            raise ValueError('unpaired modes')
        counts = {}
        for (key, trial), r in sorted(data.items()):
            ref = runs['original'][key, trial]
            if any(r[k] != ref[k] for k in ('lang', 'prompt_sha256', 'params', 'suite')):
                raise ValueError('changed prompt or sampling')
            ids = r['output_ids']
            text = tok.decode(ids, skip_special_tokens=False)
            stream, answer, thinking, marker = languages(text)
            label = counts.setdefault(r['lang'], dict(answer=Counter(), markers=Counter()))
            label['answer'][answer] += 1
            label['markers'][marker] += 1
            if r['lang'] != 'zh':
                continue
            if answer != 'zh' or marker != 'no_marker':
                common.discard(key)
            if marker != 'no_marker':
                unmarked.discard(key)
                continue
            pieces = [count(t) for t in ids]
            total = len(HAN.findall(text))
            if total < sum(pieces):
                raise ValueError('invalid per-piece accounting')
            requests.append(dict(mode=mode, id=key, trial=trial, suite=r['suite'], answer=answer,
                                 tokens=len(ids), elapsed_ns=r['elapsed_ns'], han_pieces=sum(n > 0 for n in pieces),
                                 han_characters=total, split_han=total - sum(pieces)))
        breakdown[mode] = counts
    return requests, breakdown, sorted(unmarked), sorted(common)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--server', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--teacher', type=Path, default=ROOT / '.run/models/teacher')
    p.add_argument('--freeze', type=Path, default=ROOT / 'evidence/release/freeze.json')
    p.add_argument('--phase', choices=['greedy', 'sample'], default='greedy')
    a = p.parse_args()
    freeze = load(a.freeze)
    assert freeze['panel'] == 'independent'
    metadata, runs, proof = {}, {}, {}
    for name in MODES:
        folder = a.server / name / a.phase
        m, r = completed(folder)
        assert m['mode'] == name and m['split'] == 'test' and m['phase'] == a.phase
        assert m['freeze'] == freeze and m['prompts_sha256'] == freeze['test_sha256']
        assert m['target'] == freeze['teacher_revision'] and m['stopping'] == 'natural_eos_or_cap'
        if name == 'candidate':
            assert m['draft_sha256'] == freeze['candidate_sha256']
        metadata[name], runs[name] = m, r
        proof[name] = sha(folder / 'raw.jsonl')
    assert len({m['schedule_sha256'] for m in metadata.values()}) == 1
    trials = 3 if a.phase == 'greedy' else 2
    total = 200 if a.phase == 'greedy' else 20
    ids = {k for k, t in runs['ar']}
    assert len(ids) == total and runs['ar'].keys() == {(i, t) for i in ids for t in range(trials)}
    rows, languages_by_mode, unmarked, common = observe(runs, tokenizer(a.teacher))
    included = {'all_no_thinking_markers': unmarked, 'all_modes_chinese': common}
    dest = a.out / a.phase
    groups = {}
    for key, cohort in included.items():
        if len(cohort) < 2:
            groups[key] = dict(ids=cohort, prompts=len(cohort))
            continue
        stats = paired(rows, cohort)
        for name, values in stats['modes'].items():
            sample = [runs[name][i, t] for i in cohort for t in range(trials)]
            aggregate = summarize(sample)
            assert abs(aggregate['tokens_s'] - values['rates'][0]) < 1e-9
            values['al'] = aggregate['al']
            values['acceptance'] = aggregate.get('acceptance_rate')
        groups[key] = dict(ids=cohort, **stats)
        print(a.phase, key, len(cohort), stats['modes']['candidate']['rates'])
    ledger = dest / 'han-counts.jsonl'
    pin(ledger, b''.join(map(dumps, rows)))
    pin(dest / 'actual-outputs.json', dumps(dict(groups=groups, phase=a.phase, detector=sha(ROOT/'scripts/data_audit.py'),
        counts=languages_by_mode, sources=proof, sha256=sha(ledger), driver=sha(Path(__file__)),
        pairing=sha(ROOT/'research/capacity_design/han_throughput.py'), draws=5000, all_modes=list(MODES),
        denominator='Full elapsed seconds, including all mixed-language output and prefill',
        columns=['all emitted tokens', 'pieces individually decoding to at least one Han character',
                 'Han characters in the decoded complete answer'])))


if __name__ == '__main__':
    main()
