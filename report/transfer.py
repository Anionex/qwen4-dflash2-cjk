"""Plot paired training transfer and bilingual continuation speed from public ledgers."""
import argparse
import json
from pathlib import Path

from artifacts import HERE, ROOT, clean, save_svg, sha, staging, write_outputs

MARKER = 'transfer.values.json'
MODES = ['original','incoai','Window1600','MixEarly','Window4800','Tiled9600']
STEPS = [400,800,1600,3200,4800,6400]


def inputs():
    root = ROOT/'evidence'
    rate = root/'capacity/learning-rate.json'
    panel = root/'flores200/primary'
    trial = panel/'trials.jsonl'
    summary = json.loads((panel/'summary.json').read_bytes())
    assert sha(trial) == summary['table_sha256']
    assert summary['all']['n'] == 100 and summary['sentence_draws'] == 20000
    assert summary['analysis'] == sha(ROOT/'research/flores200/analyze.py')
    study = json.loads(rate.read_bytes())
    assert study['right'] == 'window6400-03' and study['left'] == 'window6400-01'
    series = {}
    for group, size in [('training',17),('dev',57)]:
        curves = {}
        for side in ('left','right'):
            rows = [study['contrasts'][str(i)][group][side] for i in STEPS]
            assert all(v['counts']['rows'] == size for v in rows)
            curves[side] = [v['al_percent'] for v in rows]
        series[group] = dict(answers=size, curves=curves)
    follow = root/'flores200/followup/primary'
    release = json.loads((follow/'summary.json').read_bytes())
    assert sha(follow/'trials.jsonl') == release['table_sha256']
    assert release['analysis'] == summary['analysis'] and release['sentence_draws'] == 20000
    assert release['all']['ids'] == summary['all']['ids']
    for lang in ['zh-Hans', 'en']:
        for m in ['ar','original','incoai']:
            assert release['all']['languages'][lang][m]['tps'][0] == summary['all']['languages'][lang][m]['tps'][0]
    multipliers = {l: [(release if m == 'Tiled9600' else summary)['all']['languages'][l][m]['relative_to_ar'] for m in MODES]
                   for l in ['zh-Hans','en']}
    return dict(steps=STEPS, percent_vs_incoai=series, modes=MODES, speed_vs_ar=multipliers,
                sources={str(p.relative_to(ROOT)):sha(p) for p in [
                    rate, panel/'summary.json', trial, follow/'summary.json', follow/'trials.jsonl', HERE/'artifacts.py', Path(__file__).resolve()]})


def render(d, folder):
    import matplotlib as mpl
    from matplotlib import pyplot as plt
    import numpy as np
    ink, muted, rule = '#142F43', '#485E70', '#DCE4E8'
    blue, green, orange = '#346DA2', '#00776F', '#B25324'
    with mpl.rc_context({'svg.hashsalt':'qwen4-transfer', 'font.family':'DejaVu Sans',
                         'axes.unicode_minus':True, 'font.size':8, 'text.color':ink}):
        fig = plt.figure(figsize=(7.55,2.93), facecolor='white')
        def axis(x,w,caption):
            a = fig.add_axes([x,.244,w,.56])
            for b in a.spines.values():
                b.set_visible(False)
            a.tick_params(axis='both', colors=muted, length=0, pad=3, labelsize=7.1)
            a.set_axisbelow(True)
            fig.text(x,.938,caption,weight='bold',fontsize=9.2,va='center')
            return a
        a = axis(.061,.432,'A   Fit and transfer on Chinese responses')
        a.yaxis.grid(color=rule, linewidth=.65)
        a.set_xlim(140,7060)
        a.set_xticks([800,1600,3200,4800,6400], ['0.8','1.6','3.2','4.8','6.4'])
        a.set_ylim(-1.4,19.65)
        a.set_yticks([0,4,8,12,16], ['0','4','8','12','16'])
        a.set_xlabel('Updates (thousands)', color=muted, labelpad=3.6)
        a.set_ylabel('Replay AL change (%)', color=muted, labelpad=2)
        a.axhline(0, lw=.7, color=muted)
        for side, color, marker in [('right',green,'o'), ('left',blue,'s')]:
            for group, linestyle in [('training','-'),('dev',(0,(3,2)))]:
                v = np.array(d['percent_vs_incoai'][group]['curves'][side])
                a.plot(STEPS, v[:,0], linestyle=linestyle, color=color, marker=marker,
                       markeredgecolor=color, markersize=3.6, markeredgewidth=.9,
                       markerfacecolor=color if group=='training' else 'white', linewidth=1.25)
                a.vlines(STEPS[-1], v[-1,1], v[-1,2], color=color, lw=.9)
        fig.text(.061,.85,'Solid: training (17)     Dashed: validation (57)', color=muted, fontsize=7.6)
        fig.text(.061,.033,'Peak learning rate', color=muted,fontsize=7.7)
        fig.text(.218,.033,'■  1 × 10⁻⁵', color=blue,fontsize=7.7)
        fig.text(.338,.033,'●  3 × 10⁻⁵', color=green,fontsize=7.7)

        b = axis(.659,.318,'')
        fig.text(.553,.938,'B   Paired FLORES-200 continuation', weight='bold', fontsize=9.2, va='center')
        fig.text(.553,.85,'100 sentence IDs per language, three trials',color=muted,fontsize=7.6)
        b.set_xticks([.88,.92,.96,1,1.04,1.08], ['.88','.92','.96','1.00','1.04','1.08'])
        b.set_xlim(.86,1.087)
        b.set_ylim(-.48,5.48)
        b.set_yticks(range(6), ['RadixArk','IncoAI','Window1600','MixEarly','Window4800','CJK (ours)'][::-1])
        b.xaxis.grid(color=rule, linewidth=.65)
        b.axvline(1, lw=.86, color=muted, linestyle=(0,(3.5,2)))
        b.set_xlabel('Throughput / target only', color=muted, labelpad=3.6)
        for lang, style, dy, symbol in [('zh-Hans',orange,.1,'o'),('en',blue,-.1,'s')]:
            for j, (p,lo,hi) in enumerate(d['speed_vs_ar'][lang]):
                b.errorbar(p,5-j+dy,xerr=[[p-lo],[hi-p]],color=style,linewidth=1.15,capsize=2.1,
                           fmt=symbol,markersize=4.1,markeredgecolor='white',markeredgewidth=.5)
        fig.text(.62,.033,'●  Simplified Chinese', color=orange, fontsize=7.7)
        fig.text(.831,.033,'■  English', color=blue, fontsize=7.7)
        try:
            save_svg(fig, folder/'transfer.svg')
            fig.savefig(folder/'transfer.png', dpi=360, metadata={'Software':'Anionex'})
        finally:
            plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=HERE/'figures')
    p.add_argument('--clean', action='store_true')
    args = p.parse_args()
    if args.clean:
        print(json.dumps(clean(args.out, MARKER, r'transfer\.(png|svg)')))
    else:
        values = inputs()
        with staging(args.out) as tmp:
            render(values, Path(tmp))
            print(json.dumps(write_outputs(args.out, MARKER, Path(tmp), values)))
