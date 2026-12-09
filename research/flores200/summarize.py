"""Build the Markdown diagnostic from verified per-request ledgers and summary files."""
import argparse
import json
from pathlib import Path

from analyze import DRAWS, MODES, ROOT, SEED, sha, read_panel

NAMES = dict(ar='No draft', original='RadixArk', incoai='IncoAI')


def label(m):
    return NAMES.get(m, m)


def ci(v, signed=False, places=2):
    if not v:
        return '—'
    sig = '+' if signed else ''
    x, lo, hi = [format(u, f'{sig}.{places}f') for u in v]
    return f'{x} [{lo}, {hi}]'


def load(folder, phase):
    _, proof = read_panel(folder, phase)
    s = json.loads((folder/phase/'summary.json').read_bytes())
    assert s['seed'] == SEED and s['sentence_draws'] == DRAWS
    assert s['table_sha256'] == proof['table_sha256']
    assert sha(Path(__file__).with_name('analyze.py').read_bytes()) == s['analysis']
    return s


def describe(s, panel):
    full = s['all']
    out = [f'[Per-request timing]({panel}/trials.jsonl) · [Settings and hashes]({panel}/measurements.json) · '
           f'[Counts, intervals and trial rates]({panel}/summary.json)', '']
    for lang, modes in full['languages'].items():
        out.extend([f'### {lang}', '',
           '| Draft | Output tok/s [95% CI] | Trial SD | AL [95% CI] | Accepted, % [95% CI] | vs plain | Off-language / 300 |',
           '|---|---:|---:|---:|---:|---:|---:|'])
        for m in MODES:
            a = modes[m]
            count = s['diagnostics'][lang][m]['deviations']
            out.append(f"| {label(m)} | {ci(a['tps'])} | {a['tps_sd']:.2f} | {ci(a.get('al'), places=3)} | "
                       f"{ci(a.get('acceptance_pct'))} | {a['relative_to_ar'][0]:.4f}× | {count} |")
        out.append('')
    if panel == 'primary':
        out.extend(['### Chinese throughput needed at unchanged English speed', '',
             '| Draft | Extra speed to match English multiplier, % | Required zh-Hans tok/s | Extra speed for 1.20× RadixArk, % |',
             '|---|---:|---:|---:|'])
        z = full['languages']['zh-Hans']
        target = z['original']['tps'][0]*1.2
        for m, g in full['gaps']['zh-Hans'].items():
            remaining = 100*(target/z[m]['tps'][0]-1)
            out.append(f"| {label(m)} | {ci(g['match_english_pct'], True)} | {g['tps_needed_at_same_ar']:.2f} | {remaining:+.2f} |")
        out.extend(['', f'The separate 20% target is **{target:.2f} zh-Hans tok/s**. '
            'Matching the English multiplier holds each draft’s English throughput fixed. '
            'The multiplier is draft throughput divided by target-only throughput in the same language. '
            'Divide the English multiplier by the Chinese multiplier and subtract one to obtain the gap.', ''])
    for key, title in [('all', 'All paired sentences'), ('common', 'Common language-matched sentences')]:
        cohort = s[key]
        out += [f"### {title} · {cohort['n']} IDs", '']
        if not cohort['n']:
            out += ['There are no complete IDs under this joint filter. See per-language subsets in the linked JSON.', '']
            continue
        if key == 'common':
            out.extend(['Each included sentence passed the visible-language and script check for **every** model, '
                        'language and repetition in this panel. Subset membership depends on model outputs.', '',
                        '| Draft | '+' | '.join(f'{l} tok/s' for l in cohort['languages'])+' |',
                        '|---|'+'---:|'*len(cohort['languages'])])
            for m in MODES:
                out.append('| '+label(m)+' | '+' | '.join(f"{d[m]['tps'][0]:.2f}" for d in cohort['languages'].values())+' |')
            out.append('')
        out.extend(['| Draft | Reference | '+' | '.join(f'{l} change, % [95% CI]' for l in cohort['languages'])+' |',
                    '|---|---|'+'---:|'*len(cohort['languages'])])
        for pair, values in cohort['comparisons'].items():
            k, ref = pair.split('_')
            out.append(f'| {label(k)} | {label(ref)} | '+' | '.join(ci(v['relative_tps_pct'], True) for v in values.values())+' |')
        out.append('')
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT/'evidence/flores200')
    parser.add_argument('--primary-only', action='store_true')
    parser.add_argument('--release', action='store_true', help='Write the separate frozen-model follow-up.')
    args = parser.parse_args()
    if args.release:
        from followup import NAME, WEIGHT
        from measure_panel import CUSTOM
        from unittest.mock import patch
        dest = args.root / 'followup'
        previous = MODES[:]
        with patch.dict(CUSTOM, {NAME: WEIGHT}, clear=True), patch.dict(NAMES, {NAME: 'DFlash2-CJK'}):
            try:
                MODES[:] = ['ar', 'original', 'incoai', NAME]
                primary = load(dest, 'primary')
                zh = primary['all']['languages']['zh-Hans']
                tps = zh[NAME]['tps'][0]
                gain = 100*(tps/zh['original']['tps'][0]-1)
                vs_ar = 100*(tps/zh['ar']['tps'][0]-1)
                gap = primary['all']['gaps']['zh-Hans'][NAME]['match_english_pct'][0]
                doc = ['# FLORES-200 continuation with the frozen DFlash2-CJK draft', '',
                       f'On Simplified Chinese, DFlash2-CJK reaches **{tps:.2f} tokens/s**. '
                       f'Throughput changes by {gain:+.2f}% versus RadixArk and {vs_ar:+.2f}% versus target-only '
                       f'decoding. The Chinese speed change needed to match the English multiplier '
                       f'at fixed English throughput is {gap:+.2f}%.', '',
                       'The [protocol](../../../research/flores200/protocol.md) uses sentence IDs 1–100, three '
                       'greedy trials, one request at a time, thinking disabled and natural stopping up to 128 tokens. '
                       'The follow-up reuses byte-identical control records from the [initial study](../README.md). '
                       'The frozen draft ran later on the same GPU and engine. The analysis resamples paired sentence IDs '
                       '20,000 times. The intervals do not capture run-order effects.', '',
                       'Throughput pools all emitted tokens and request seconds, including prefill. AL divides '
                       'verified outputs by verification calls. Acceptance divides correct proposals by proposed slots. '
                       'Deviations refer to the language and script check on the output. Full panels retain all IDs.', '',
                       '## English and Simplified Chinese', '']
                doc += describe(primary, 'primary')
                if not args.primary_only:
                    doc += ['## Traditional Chinese, Japanese and Korean', '']
                    doc += describe(load(dest, 'auxiliary'), 'auxiliary')
                doc += ['[First verification and later positions](../first-verify/opening.json) · '
                        '[Position decomposition](../survival.json) · [Data credits](../../../data/benchmark-notices.md) · '
                        '[Table generator](../../../research/flores200/summarize.py)', '']
                (dest/'README.md').write_text('\n'.join(doc), encoding='utf-8')
            finally:
                MODES[:] = previous
        return
    doc = ['# How much faster would Chinese continuation need to be?', '',
           'See [the frozen release and its paired controls](followup/README.md) for the final draft. '
           'The six modes below are the original diagnostic panel.', '',
           'The [protocol](../../research/flores200/protocol.md) fixes the first 100 FLORES-200 devtest sentence IDs, '
           'three trials, one client, greedy decoding, thinking off, natural EOS and a 128-token cap. '
           'All six modes used the same RTX PRO 6000 and frozen NVFP4 target. '
           'The three project checkpoints were chosen before collection. This diagnostic is separate from model selection and release acceptance.', '',
           'Rates pool emitted tokens over end-to-end seconds. Trial SD is the sample standard deviation of the three pooled rates. '
           'AL divides outputs with at least one verification by their aggregate verification count. '
           'Acceptance counts correct proposals over all proposed slots. '
           'Brackets show paired percentile intervals from 20,000 resamples of complete sentence IDs. '
           'They describe sentence variation. All-mode measurements are serial, so time drift remains possible.', '',
           '## English and Simplified Chinese', '']
    doc += describe(load(args.root, 'primary'), 'primary')
    if not args.primary_only:
        doc += ['## Traditional Chinese, Japanese and Korean', '']
        doc += describe(load(args.root, 'auxiliary'), 'auxiliary')
    doc += ['[Input commitments](commitment.json) · [Data credits and license](../../data/benchmark-notices.md) · '
            '[Table generator](../../research/flores200/summarize.py)', '']
    (args.root/'README.md').write_text('\n'.join(doc), encoding='utf-8')


if __name__ == '__main__':
    main()
