"""Rebuild the independent language and prefix-survival figure from paired evidence."""
import argparse
import json
from pathlib import Path
from math import isclose

from artifacts import HERE, ROOT, clean, save_svg, sha, staging, write_outputs

MARKER = "heldout.values.json"
GROUPS = {"zh": "Chinese", "ja": "Japanese", "ko": "Korean", "en": "English", "code": "Code"}


def inputs():
    root = ROOT / "evidence"
    files = [root / p for p in ("release/freeze.json", "server/report-greedy.json",
                                "summary/positions.json", "summary/chinese_speed.json")]
    seal, raw, pos, simultaneous = (json.loads(p.read_bytes()) for p in files)
    assert seal["panel"] == "independent" and seal["test_rows"] == 200
    assert raw["split"] == "test" and raw["phase"] == "greedy" and not raw["settings_differences"]
    assert raw["metadata"]["candidate"]["freeze"] == seal
    assert simultaneous["candidate_sha256"] == seal["candidate_sha256"]
    assert raw["bootstrap_draws"] == 2000
    changes, survival = {}, {}
    for key, name in GROUPS.items():
        group = raw["groups"][key]
        a, b = (group["metrics"][m] for m in ("original", "candidate"))
        v = group["candidate_vs"]["original"]
        assert v["prompts"] == a["prompts"] == b["prompts"] and len(b["trials"]) == len(a["trials"]) == 3
        assert isclose(v["speedup"], b["tokens_s"] / a["tokens_s"])
        changes[name] = dict(prompts=a["prompts"], pct=[100*(x-1) for x in
                             [v["speedup"], *v["speedup_ci95"]]])
    for m in ("original", "candidate"):
        cell = pos["groups"]["zh"]["modes"][m]
        ref = raw["groups"]["zh"]["metrics"][m]
        hist = cell["histogram"]
        assert sum(hist) == ref["verifies"] and len(hist) == 8
        assert sum(i*n for i, n in enumerate(hist)) == ref["accepted"]
        assert all(isclose(sum(hist[i:])/sum(hist), point[0]) for i, point in enumerate(cell["survival"], 1))
        survival[m] = [100 * x[0] for x in cell["survival"]]
    return dict(changes=changes, survival=survival, weights=seal["candidate_sha256"],
                sources={p.relative_to(ROOT).as_posix(): sha(p) for p in
                         [*files, Path(__file__).resolve(), HERE/"artifacts.py"]})


def draw(d, dest):
    import matplotlib as mpl
    from matplotlib import pyplot as plt
    import numpy as np
    ink, minor, grid = "#112d41", "#425e73", "#d8e2e8"
    teal, blue = "#00796E", "#335F98"
    with mpl.rc_context({"svg.hashsalt": "cjk-heldout-v1", "font.family": "DejaVu Sans",
                         "text.color": ink, "font.size": 8, "axes.unicode_minus": True}):
        fig = plt.figure(figsize=(7.55, 2.69), facecolor="white")
        def panel(x, w):
            ax = fig.add_axes([x, .218, w, .565])
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.tick_params(length=0, colors=minor, labelsize=7.5, pad=3)
            ax.set_axisbelow(True)
            return ax
        for x, title, subtitle in [
            (.015, "A   Throughput gain over RadixArk", "Paired by prompt, three trials per mode"),
            (.556, "B   Chinese prefix survival", "Share of verification calls with at least k matches")]:
            fig.text(x, .936, title, weight="bold", fontsize=9.25, va="center")
            fig.text(x, .835, subtitle, color=minor, fontsize=7.55)
        a, b = panel(.163, .268), panel(.612, .352)
        a.set_xlim(-3.6, 8.2)
        a.set_ylim(-.6, 4.6)
        a.set_yticks([], [])
        a.set_xticks([-3, 0, 3, 6], ["−3%", "0", "+3%", "+6%"])
        a.grid(axis="x", color=grid, linewidth=.65)
        a.axvline(0, color=minor, lw=.8)
        for j, (name, row) in enumerate(d["changes"].items()):
            point, lo, hi = row["pct"]
            y = 4-j
            tone = teal if lo > 0 else blue
            a.text(-.555, y, name, va="center", transform=a.get_yaxis_transform(), fontsize=8)
            a.text(-.04, y, str(row["prompts"]), ha="right", va="center",
                   transform=a.get_yaxis_transform(), fontsize=7.2, color=minor)
            a.errorbar(point, y, xerr=[[point-lo], [hi-point]], fmt="o", capsize=2.7, color=tone,
                       markeredgecolor="white", markeredgewidth=.75, markersize=5.9, lw=1.4)
            a.text(1.045, y, f"{point:+.2f}%", transform=a.get_yaxis_transform(), va="center",
                   weight="bold", fontsize=7.8, color=tone)
        fig.text(.015, .033, "Prompt counts at left. Bars show paired 95% intervals.", color=minor, fontsize=7.35)
        b.set_xlim(.6, 7.4)
        b.set_ylim(0, 67)
        b.set_xticks(range(1, 8))
        b.set_yticks([0, 20, 40, 60], ["0", "20%", "40%", "60%"])
        b.grid(axis="y", color=grid, linewidth=.65)
        k = np.arange(1, 8)
        for method, color, marker in [("candidate", teal, "o"), ("original", blue, "s")]:
            b.plot(k, d["survival"][method], lw=1.45, color=color, marker=marker, markersize=4.15,
                   markerfacecolor=color if method == "candidate" else "white", markeredgewidth=.9)
        fig.text(.605, .033, "●   DFlash2-CJK", color=teal, weight="bold", fontsize=7.55)
        fig.text(.795, .033, "□   RadixArk DFlash2", color=blue, fontsize=7.55)
        try:
            save_svg(fig, dest / "heldout.svg")
            fig.savefig(dest / "heldout.png", dpi=360, metadata={"Software":"Anionex"})
        finally:
            plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE / "figures")
    p.add_argument("--clean", action="store_true")
    a = p.parse_args()
    if a.clean:
        print(clean(a.out, MARKER, r"heldout\.(png|svg)"))
    else:
        if not __debug__:
            p.error("verification requires Python without -O")
        data = inputs()
        with staging(a.out) as tmp:
            draw(data, Path(tmp))
            print(write_outputs(a.out, MARKER, Path(tmp), data))
