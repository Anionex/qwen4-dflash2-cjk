"""Rebuild the pilot uncertainty and rejection diagnostic from the published ledgers."""
import argparse
import json
from pathlib import Path

from artifacts import HERE, ROOT, clean, save_svg, sha, staging, write_outputs


SOURCES = ("pilot/rank-early.json", "vprefix/report-96-128-192.json")
CHECKPOINTS = (
    ("A@50", "A · 50"), ("B@50", "B · 50"), ("C@50", "C · 50"),
    ("C1@100", "C · 100"), ("C1@200", "C · 200"), ("C3@200", "C · 200, high LR"),
    ("Early@100", "Early · 100"), ("greedyB@50", "Greedy B · 50"),
)
MARKER = "screening.values.json"


def data(root):
    rank, trials = [json.loads((root / f).read_bytes()) for f in SOURCES]
    if rank["reference"] != "incoai" or rank["split"] != "validation" or rank["draws"] != 2000:
        raise ValueError("wrong reference, split or bootstrap")
    points = []
    for key, label in CHECKPOINTS:
        m = rank["checkpoints"][key]
        lo, hi = m["paired_95_interval"]
        if not 0 < lo <= m["score"] <= hi or m["groups"]["all"]["prompts"] != 98:
            raise ValueError("invalid screening estimate")
        points.append(dict(key=key, label=label, score=m["score"], lo=lo, hi=hi))
    g = trials["caps"]["128"]["incoai"]["groups"]["all"]
    if g["prompts"] != 98 or g["reached"][0] != g["verifies"] or len(g["reached"]) != 7:
        raise ValueError("different validation walk")
    slots = []
    for i, (n, f, r, c) in enumerate(zip(g["reached"], g["first_failure"], g["ranking_miss"],
                                          g["coverage_miss"], strict=True)):
        if not (n > 0 and r >= 0 and c >= 0 and r + c == f <= n):
            raise ValueError("first misses do not partition into coverage and ranking")
        slots.append(dict(slot=i+1, reached=n, ranking_miss=r, coverage_miss=c))
    return dict(checkpoints=points, slots=slots, sources={f: sha(root/f) for f in SOURCES},
                script_sha256=sha(Path(__file__)), artifacts_sha256=sha(HERE/"artifacts.py"))


def render(d, dest):
    import matplotlib as mpl
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter
    ink, muted, rule = "#142F43", "#485E70", "#DCE4E8"
    cyan, blue, orange = "#007B71", "#346DA2", "#CB723B"
    mpl.rcParams.update({"svg.hashsalt": "qwen4-screening", "font.family": "DejaVu Sans",
                         "axes.unicode_minus": True, "font.size": 8, "text.color": ink})
    fig = plt.figure(figsize=(7.5, 2.77), facecolor="white")
    a = fig.add_axes((.157, .183, .312, .665))
    b = fig.add_axes((.574, .183, .407, .665))
    for ax, axis in ((a, "x"), (b, "y")):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=muted, labelsize=7.5, pad=3)
        ax.grid(which="major", axis=axis, color=rule, lw=.6)
        ax.set_axisbelow(True)
    for x, text in ((.009, "A   Change from IncoAI"), (.525, "B   First miss by proposal position")):
        fig.text(x, .976, text, fontsize=9.7, weight="bold", va="top")
    fig.text(.01, .893, "Weighted walk score with paired 95% intervals", fontsize=7.6,
             color=muted, va="top")
    a.axvline(0, lw=.8, ls="--", color=muted)
    a.set_xlim(-1.34, 1.34)
    a.set_xticks([-1, -.5, 0, .5, 1])
    a.xaxis.set_major_formatter(PercentFormatter(100, decimals=1))
    a.set_ylim(len(d["checkpoints"])-.5, -.5)
    a.set_yticks(range(len(d["checkpoints"])), [p["label"] for p in d["checkpoints"]])
    for y, p in enumerate(d["checkpoints"]):
        color = cyan if p["key"].startswith(("C", "Early")) else blue
        low, center, high = (100*(p[k]-1) for k in ("lo", "score", "hi"))
        a.hlines(y, low, high, color=color, lw=1.3)
        a.vlines([low, high], y-.1, y+.1, lw=.85, color=color)
        a.scatter(center, y, color=color, s=20, edgecolor="white", lw=.65, zorder=3)
    a.set_xlabel("Relative change", color=muted, labelpad=4)
    slots = [s["slot"] for s in d["slots"]]
    heights = [[100*s[field]/s["reached"] for s in d["slots"]]
               for field in ("ranking_miss", "coverage_miss")]
    b.set_xticks(slots)
    b.set_ylim(0, 39)
    b.set_yticks([0, 10, 20, 30], labels=["0%", "10%", "20%", "30%"])
    b.bar(slots, heights[0], width=.65, color=blue, label="In top 16, missed")
    b.bar(slots, heights[1], width=.65, color=orange, bottom=heights[0], label="Outside top 16")
    for x, low, high in zip(slots, *heights):
        b.text(x, low+high+.9, f"{low+high:.1f}", ha="center", va="bottom", fontsize=7.2)
    b.legend(loc="lower left", bbox_to_anchor=(-.115, .993), borderaxespad=0, ncol=2,
             fontsize=7.4, handlelength=1.2, handletextpad=.5, columnspacing=1.1, frameon=False)
    b.set_xlabel("Position reached within the block", color=muted, labelpad=4)
    save_svg(fig, dest/"screening.svg")
    fig.savefig(dest/"screening.png", dpi=340, metadata={"Software": "Anionex"})
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE/"figures")
    p.add_argument("--clean", action="store_true")
    a = p.parse_args()
    if a.clean:
        print(clean(a.out, MARKER, r"screening\.(png|svg)"))
        return
    d = data(ROOT/"evidence")
    with staging(a.out) as tmp:
        render(d, Path(tmp))
        print(write_outputs(a.out, MARKER, Path(tmp), d))


if __name__ == "__main__":
    main()
