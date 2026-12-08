"""Plot the ranked online validation candidates from scripts/select_online.py.

    python report/finalists.py evidence/online/selection.json --label 'C400=CE · 400'
    python report/finalists.py --clean

The forest plots share a relative scale. Each interval comes directly from its
own paired bootstrap distribution, including the joint selection score.
"""
import argparse
import json
import math
from pathlib import Path
import re
import textwrap

from artifacts import HERE, ROOT, clean, safe_text, save_svg, sha, staging, write_outputs


MARKER = "finalists.values.json"
PROMPTS = "bc9277f5945ee2db560b45d1e95da5a1d02c3839f3461cb7ad2c5d7e3bebee50"
WEIGHTS = {"zh": 60, "ja": 10, "ko": 10, "en": 10, "code": 10}
PANELS = (("score", "A   Selection score"), ("speed", "B   End-to-end speed"),
          ("al", "C   Acceptance length"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), "invalid source digest")
    return value


def positive(x):
    require(type(x) in (int, float) and math.isfinite(x) and x > 0, "expected a finite positive ratio")
    return x


def measure(item, key):
    center = positive(item[key])
    low, high = map(positive, item["paired_95_intervals"][key])
    require(low <= high, "inverted paired interval")
    if key == "score":
        check = math.sqrt(positive(item["speed"]) * positive(item["al"]))
    else:
        ratios = item[key + "_by_language"]
        require(ratios.keys() == WEIGHTS.keys(), "incomplete language ratios")
        check = math.exp(sum(w * math.log(positive(ratios[k])) for k, w in WEIGHTS.items()) / 100)
    require(math.isclose(center, check, rel_tol=1e-12), "inconsistent weighted " + key)
    return dict(ratio=center, paired_95_ratio=[low, high], change_pct=100 * (center - 1),
                paired_95_pct=[100 * (x - 1) for x in (low, high)])


def data(path, labels=()):
    raw = json.loads(path.read_bytes())
    require(raw["split"] == "validation" and raw["reference"] == "incoai"
            and raw["prompts_sha256"] == PROMPTS and raw["prompts"] == 98
            and type(raw["repeats"]) is int and raw["repeats"] >= 2,
            "expected repeated online validation on the fixed 98 prompts against IncoAI")
    require(raw["weights"] == WEIGHTS and raw["seed"] == 42 and raw["draws"] == 2000,
            "different weights or bootstrap settings")
    require(raw["interval"] == "Paired prompt bootstrap within language and suite. No search correction.",
            "different interval protocol")
    candidates, ranking, manifests = raw["candidates"], raw["ranking"], raw["manifest_sha256"]
    require(candidates and set(ranking) == set(candidates) and len(ranking) == len(candidates)
            and set(manifests) == set(candidates) | {"incoai"}, "incomplete candidate or manifest grid")
    aliases = {}
    for arg in labels:
        key, sep, value = arg.partition("=")
        require(sep and key in candidates and key not in aliases and
                re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 ._+·()–-]*", value), "invalid or duplicate display label")
        aliases[key] = safe_text(value.strip())
    rows = []
    for key in ranking:
        require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", key)
                and key.lower() not in ("incoai", "ar", "mtp"), "invalid candidate alias")
        item = candidates[key]
        metrics = {name: measure(item, name) for name, _ in PANELS}
        rows.append(dict(alias=safe_text(key), label=aliases.get(key, key), metrics=metrics,
                         weights_sha256=digest(item["weights"]), config_sha256=digest(item["config"]),
                         manifest_sha256=digest(manifests[key])))
    require(len({r["label"].casefold() for r in rows}) == len(rows), "ambiguous display labels")
    order = sorted(candidates, key=lambda k: (-candidates[k]["score"], -candidates[k]["speed"], k))
    require(order == ranking and order[0] == raw["winner"], "ranking or selection mismatch")
    require(raw["candidate_sha256"] == rows[0]["weights_sha256"]
            and raw["config_sha256"] == rows[0]["config_sha256"], "selected artifact mismatch")
    return dict(split="validation", reference="incoai", winner=order[0], prompts=98,
                repeats=raw["repeats"], prompts_sha256=PROMPTS, language_weights=WEIGHTS,
                reference_manifest_sha256=digest(manifests["incoai"]), draws=2000, seed=42,
                formula="100 × (ratio to IncoAI − 1). Score is the geometric mean of weighted speed and AL ratios.",
                interval="Paired 95% prompt bootstrap within language and suite. Repeats stay together. "
                         "No correction for candidate search.",
                synthetic=raw.get("synthetic", False) is True, candidates=rows,
                selection_sha256=sha(path), script_sha256=sha(Path(__file__)),
                artifacts_sha256=sha(HERE / "artifacts.py"))


def percent(x):
    return (f"{x:+.2f}%" if round(x, 2) else "0.00%").replace("-", "−")


def axis_limit(rows):
    largest = max(abs(value) for row in rows for m in row["metrics"].values()
                  for value in (m["change_pct"], *m["paired_95_pct"]))
    extent = max(.5, largest)
    unit = 10 ** math.floor(math.log10(extent))
    return next(unit * k for k in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if unit * k >= extent)


def render(d, dest):
    import matplotlib as mpl
    from matplotlib import pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    from matplotlib.textpath import TextToPath

    ink, muted, rule = "#142F43", "#485E70", "#DCE4E8"
    teal, blue = "#007B71", "#346DA2"
    rows = d["candidates"]
    limit = axis_limit(rows)
    with mpl.rc_context({"svg.hashsalt": "qwen4-finalists", "font.family": "DejaVu Sans",
                         "font.size": 8, "text.color": ink, "axes.unicode_minus": True}):
        # Keep paper-size type for long checkpoint names. Wrap before widening a row.
        ruler, font = TextToPath(), FontProperties(size=7.8, weight="bold")

        def wrap(name):
            for width in range(min(24, len(name)), 0, -1):
                lines = textwrap.wrap(name, width=width)
                if all(ruler.get_text_width_height_descent(s, font, False)[0] < 87 for s in lines):
                    return "\n".join(lines)

        names = [wrap(row["label"]) for row in rows]
        row_height = max(.255, .07 + .138 * max(s.count("\n") + 1 for s in names))
        width, bottom = 7.5, .705
        plot_height = len(rows) * row_height
        top = bottom + plot_height
        height = top + .268 + (.215 if d["synthetic"] else 0)
        fig = plt.figure(figsize=(width, height), facecolor="white")

        def text(x, y, s, **kwargs):
            fig.text(x / width, y / height, s, va="center", **kwargs)

        def rule_at(y, color=rule):
            fig.add_artist(Line2D([.004, .996], [y / height] * 2,
                                  transform=fig.transFigure, lw=.55, color=color, zorder=-1))

        if d["synthetic"]:
            text(width / 2, height - .096, "SYNTHETIC LAYOUT PREVIEW", ha="center",
                 color="#A34E25", weight="bold", fontsize=8.3)
        text(.055, top + .13, "Online validation", weight="bold", fontsize=8.85)
        fig.add_artist(Rectangle((.004, (top - row_height) / height), .992, row_height / height,
                                 transform=fig.transFigure, facecolor="#ECF6F4", ec="none", zorder=-2))
        rule_at(top, "#A9BBC6")
        for j, name in enumerate(names):
            text(.055, top - (j + .5) * row_height, name, fontsize=7.8,
                 color=teal if not j else ink, weight="bold" if not j else "normal")
            rule_at(top - (j + 1) * row_height)

        for i, (key, title) in enumerate(PANELS):
            left = 1.365 + i * 2.045
            text(left, top + .13, title, weight="bold", fontsize=8.85)
            ax = fig.add_axes((left / width, bottom / height, 1.393 / width, plot_height / height),
                              facecolor="none")
            ax.spines[:].set_visible(False)
            ax.set_yticks([])
            ax.set_ylim(len(rows), 0)
            ax.set_xlim(-1.14 * limit, 1.14 * limit)
            ax.set_xticks([-limit, 0, limit], [f"−{limit:g}%", "0%", f"+{limit:g}%"])
            ax.tick_params(length=0, labelsize=7.3, colors=muted, pad=3)
            for x in (-limit, limit):
                ax.axvline(x, color=rule, lw=.55, zorder=0)
            ax.axvline(0, color=muted, lw=.85, ls=(0, (3, 2)), zorder=1)
            for j, row in enumerate(rows):
                metric = row["metrics"][key]
                lo, hi = metric["paired_95_pct"]
                y, color = j + .5, teal if not j else blue
                ax.hlines(y, lo, hi, lw=1.25, color=color)
                ax.vlines([lo, hi], y-.109, y+.109, lw=.9, color=color)
                ax.scatter(metric["change_pct"], y, marker="D" if not j else "o", s=21,
                           color=color, edgecolor="white", lw=.63, zorder=3)
                text(left + 1.956, top - y * row_height, percent(metric["change_pct"]), ha="right",
                     fontsize=7.7, color=teal if not j else ink, weight="bold" if not j else "normal")

        rule_at(.465, "#A9BBC6")
        fig.add_artist(Line2D([.092 / width], [.309 / height], marker="D", markersize=4.3,
                              color=teal, transform=fig.transFigure, ls="none"))
        text(.204, .309, "Selected", fontsize=7.7, color=teal, weight="bold")
        text(1.08, .309, "Weighted change vs. IncoAI", fontsize=7.7)
        text(3.07, .309, f"98 prompts × {d['repeats']} repeats", fontsize=7.7)
        text(7.425, .309, "Paired 95% bootstrap intervals", ha="right", fontsize=7.7)
        text(.055, .113, "We resample prompts 2,000 times within language and suite, keeping repeats together. "
             "Intervals are unadjusted for selection.", color=muted, fontsize=7.35)
        try:
            save_svg(fig, dest / "finalists.svg")
            fig.savefig(dest / "finalists.png", dpi=340, metadata={"Software": "Anionex"})
        finally:
            plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("selection", nargs="?", type=Path, help="validation selection.json from select_online.py")
    p.add_argument("--out", type=Path, default=HERE / "figures")
    p.add_argument("--label", action="append", default=[], metavar="ALIAS=LABEL")
    p.add_argument("--clean", action="store_true")
    args = p.parse_args(argv)
    if args.clean:
        print(json.dumps(clean(args.out, MARKER, r"finalists\.(png|svg)")))
        return
    if not args.selection:
        p.error("supply the online validation selection.json")
    report = data(args.selection, args.label)
    if report["synthetic"] and not args.out.resolve().is_relative_to((ROOT / ".run").resolve()):
        p.error("synthetic previews must stay inside .run/")
    with staging(args.out) as tmp:
        render(report, Path(tmp))
        print(json.dumps(write_outputs(args.out, MARKER, Path(tmp), report), sort_keys=True))


if __name__ == "__main__":
    main()
