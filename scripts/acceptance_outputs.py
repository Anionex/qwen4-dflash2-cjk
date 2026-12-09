"""Audit actual reply languages and count Han output over full end-to-end request time."""
import argparse
from collections import Counter
from functools import lru_cache
from pathlib import Path
import sys

from bench import load, sha
from bench_report import completed, summarize
from common import ROOT, tokenizer, token_hash, read_rows
from chinese_speed import MODES
from data_audit import HAN, languages

sys.path.insert(0, str(ROOT / 'research/capacity_design'))
from han_throughput import paired
from online import dumps, pin


def observe(runs, tok, labels=None):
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
            if 'output_encoding' in r:
                raise ValueError('encoded comparison symbols require --verify with the published counts')
            ids = r['output_ids']
            text = tok.decode(ids, skip_special_tokens=False)
            stream, answer, thinking, marker = languages(text)
            if labels is not None:
                labels.append(dict(mode=mode, id=key, trial=trial, answer=answer, marker=marker,
                                   output_sha256=token_hash(ids)))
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


def replay(runs, rows, labels):
    """Verify all joins and recompute every rate without decoding scrambled symbols."""
    index = {(r['mode'], r['id'], r['trial']): r for r in labels}
    counts = {(r['mode'], r['id'], r['trial']): r for r in rows}
    assert len(index) == len(labels) and len(counts) == len(rows)
    common = {key for (key, _), r in runs['original'].items() if r['lang'] == 'zh'}
    unmarked = set(common)
    breakdown = {}
    for mode, data in runs.items():
        if data.keys() != runs['original'].keys():
            raise ValueError('unpaired modes')
        tally = {}
        for (key, trial), r in data.items():
            ref = runs['original'][key, trial]
            assert all(r[k] == ref[k] for k in ('lang', 'prompt_sha256', 'params', 'suite'))
            ident = (mode, key, trial)
            label = index.pop(ident)
            digest = r['output_sha256'] if 'output_encoding' in r else token_hash(r['output_ids'])
            assert label['output_sha256'] == digest
            group = tally.setdefault(r['lang'], dict(answer=Counter(), markers=Counter()))
            group['answer'][label['answer']] += 1
            group['markers'][label['marker']] += 1
            if r['lang'] != 'zh':
                continue
            if label['marker'] != 'no_marker' or label['answer'] != 'zh':
                common.discard(key)
            if label['marker'] != 'no_marker':
                unmarked.discard(key)
                continue
            row = counts.pop(ident)
            assert row['elapsed_ns'] == r['elapsed_ns'] and row['tokens'] == len(r['output_ids'])
            assert row['answer'] == label['answer'] and row['suite'] == r['suite']
            assert 0 <= row['han_pieces'] <= row['tokens'] and 0 <= row['split_han'] <= row['han_characters']
            assert row['han_pieces'] <= row['han_characters'] - row['split_han']
        breakdown[mode] = tally
    assert not index and not counts
    return rows, breakdown, sorted(unmarked), sorted(common)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--server', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--teacher', type=Path, default=ROOT / '.run/models/teacher')
    p.add_argument('--freeze', type=Path, default=ROOT / 'evidence/release/freeze.json')
    p.add_argument('--phase', choices=['greedy', 'sample'], default='greedy')
    p.add_argument('--verify', action='store_true', help='Recompute from published labels and counts')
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
        end = load(folder / 'complete.json')
        proof[name] = end.get('redaction', {}).get('source_raw_sha256', end['raw_sha256'])
    assert len({m['schedule_sha256'] for m in metadata.values()}) == 1
    trials = 3 if a.phase == 'greedy' else 2
    total = 200 if a.phase == 'greedy' else 20
    ids = {k for k, t in runs['ar']}
    assert len(ids) == total and runs['ar'].keys() == {(i, t) for i in ids for t in range(trials)}
    dest = a.out / a.phase
    ledger = dest / 'han-counts.jsonl'
    label_file = dest / 'answer-labels.jsonl'
    if a.verify:
        assert (dest / 'actual-outputs.json').is_file()
        labels = list(read_rows(label_file))
        observed = replay(runs, list(read_rows(ledger)), labels)
    else:
        labels = []
        observed = observe(runs, tokenizer(a.teacher), labels)
        assert replay(runs, observed[0], labels) == observed
    rows, languages_by_mode, unmarked, common = observed
    included = {'all_no_thinking_markers': unmarked, 'all_modes_chinese': common}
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
    pin(ledger, b''.join(map(dumps, rows)))
    pin(label_file, b''.join(map(dumps, labels)))
    pin(dest / 'actual-outputs.json', dumps(dict(groups=groups, phase=a.phase, detector=sha(ROOT/'scripts/data_audit.py'),
        counts=languages_by_mode, sources=proof, sha256=sha(ledger), labels_sha256=sha(label_file),
        driver=sha(Path(__file__)), scope='Language and Han counts were computed before encoding. '
            'Public replay checks hashes, joins, cohorts and rates, but cannot relabel encoded text.',
        pairing=sha(ROOT/'research/capacity_design/han_throughput.py'), draws=5000, all_modes=list(MODES),
        denominator='Full elapsed seconds, including all mixed-language output and prefill',
        columns=['all emitted tokens', 'pieces individually decoding to at least one Han character',
                 'Han characters in the decoded complete answer'])))


if __name__ == '__main__':
    main()
