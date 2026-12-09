"""Draw the five direct throughput comparisons from scripts/engine_factorial.py.

    python report/factorial.py evidence/engine/acceptance/factorial.json --out report/figures/factorial
    python report/factorial.py --clean --out report/figures/factorial

The output prefix names a PNG, an SVG and a checksum manifest with plot values.
The input contains the paired bootstrap results. No prompt ledger is opened here.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re

from artifacts import HERE, ROOT, clean, save_svg, sha, staging, write_outputs


LANGUAGES = dict(zh="Chinese", ja="Japanese", ko="Korean", en="English", code="Code")
CELLS = ("plain/incoai", "plain/candidate", "optimized/incoai", "optimized/candidate")
EDGES = {"weights_plain": (1, 0), "weights_optimized": (3, 2),
         "engine_incoai": (2, 0), "engine_candidate": (3, 1), "joint": (3, 0)}
PANELS = (("A   Draft weights", "CJK vs. Inco AI", (("weights_plain", "Plain"), ("weights_optimized", "Optimized"))),
          ("B   Engine", "Optimized vs. plain", (("engine_incoai", "Inco AI"), ("engine_candidate", "CJK"))),
          ("C   Combined", "Optimized CJK vs. plain Inco AI", (("joint", "Weights + engine"),)))
TIMING = "Aggregate visible outputs over Engine.generate wall time, including prefill."
INTERVAL = "Paired percentile intervals resampling prompts with all trials and cells together."


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(value):
    require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), "invalid evidence digest")
    return value


def positive(value):
    require(type(value) in (float, int) and math.isfinite(value) and value > 0, "invalid positive value")
    return value


def metrics(group, repeats):
    n = group["prompts"]
    require(type(n) is int and n > 1 and group["requests"] == repeats * n, "wrong prompt or request count")
    rates = {}
    for cell in CELLS:
        m = group["metrics"][cell]
        rate = positive(m["tokens_s"])
        require(type(m["outputs"]) is int and
                math.isclose(rate, positive(m["outputs"]) / positive(m["seconds"]), rel_tol=1e-12),
                "throughput disagrees with output count and elapsed time")
        rates[cell] = dict(tokens_s=rate, seconds=m["seconds"], outputs=m["outputs"])
    return rates


def measure(effect, reference):
    ratio = positive(effect["speedup"])
    change = 100 * (ratio - 1)
    require(math.isclose(ratio, reference, rel_tol=1e-12) and
            math.isclose(change, effect["speed_delta_pct"], abs_tol=1e-10, rel_tol=1e-12),
            "incorrect throughput comparison")
    interval = effect["speedup_ci95"]
    require(isinstance(interval, list) and len(interval) == 2, "missing paired speed interval")
    lo, hi = map(positive, interval)
    # A percentile interval need not bracket the observed point.
    require(lo <= hi, "inverted paired speed interval")
    return dict(ratio=ratio, paired_95_ratio=[lo, hi], change_pct=change,
                paired_95_pct=[100 * (x - 1) for x in (lo, hi)])


def data(path):
    snapshot = path.read_bytes()
    raw = json.loads(snapshot)
    require(raw["schema"] == "qwen4-engine-factorial/v1" and raw["phase"] == "greedy"
            and raw["split"] in ("test", "validation") and raw["output_cap"] == 128
            and raw["repeats"] == 3 and raw["seed"] == 20261209 and raw["timing"] == TIMING
            and raw["uncertainty"] == INTERVAL and type(raw["bootstrap_draws"]) is int
            and raw["bootstrap_draws"] > 0, "unexpected factorial protocol")
    source = raw["evidence"]
    evidence = {k: digest(source[k]) for k in ("prompts_sha256", "schedule_sha256", "environment_sha256")}
    require(isinstance(source["target"], str) and re.fullmatch("[0-9a-f]{40}", source["target"]),
            "invalid target revision")
    evidence["target"] = source["target"]
    evidence["config_sha256"] = {k: digest(source["config_sha256"][k]) for k in ("incoai", "candidate")}
    if raw["split"] == "test":
        evidence["freeze_sha256"] = digest(source["freeze_sha256"])
    else:
        require(source["freeze_sha256"] is None, "unexpected validation freeze")
    for key, keys in (("engine_source_sha256", ("plain", "optimized")),
                      ("draft_sha256", ("incoai", "candidate"))):
        evidence[key] = {k: digest(source[key][k]) for k in keys}
        require(len(set(evidence[key].values())) == 2, "missing engine or weight contrast")
    evidence["raw_sha256"] = {c: digest(source["ledgers"][c]["raw_sha256"]) for c in CELLS}
    require(len(set(evidence["raw_sha256"].values())) == 4, "duplicate measured ledger")

    groups = raw["groups"]
    totals = metrics(groups["all"], raw["repeats"])
    rows = []
    for lang, label in LANGUAGES.items():
        group = groups[lang]
        rates = metrics(group, raw["repeats"])
        effects = {name: measure(group["effects"][name], rates[CELLS[a]]["tokens_s"] / rates[CELLS[b]]["tokens_s"])
                   for name, (a, b) in EDGES.items()}
        rows.append(dict(lang=lang, label=label, prompts=group["prompts"], metrics=rates, effects=effects))
    n = sum(r["prompts"] for r in rows)
    require(n == groups["all"]["prompts"] == (200 if raw["split"] == "test" else 98),
            "incomplete language inventory")
    for cell, total in totals.items():
        require(sum(r["metrics"][cell]["outputs"] for r in rows) == total["outputs"]
                and math.isclose(sum(r["metrics"][cell]["seconds"] for r in rows),
                                 total["seconds"], rel_tol=1e-12), "language totals disagree")
    return dict(schema="qwen4-factorial-figure/v1", split=raw["split"], synthetic=bool(raw.get("synthetic")),
                phase="greedy", output_cap=128, prompts=n, repeats=3, bootstrap_draws=raw["bootstrap_draws"],
                seed=raw["seed"], timing=TIMING, interval=INTERVAL, confidence_level=.95,
                formula="100 × (throughput ratio − 1), applied separately to both percentile endpoints.",
                edges={k: dict(numerator=CELLS[a], denominator=CELLS[b]) for k, (a, b) in EDGES.items()},
                rows=rows, evidence=evidence, factorial_sha256=hashlib.sha256(snapshot).hexdigest(),
                script_sha256=sha(Path(__file__)),
                artifacts_sha256=sha(HERE / "artifacts.py"))


def scale(rows):
    values = [x for r in rows for e in r["effects"].values() for x in (e["change_pct"], *e["paired_95_pct"])]
    low, high = min(0, *values), max(0, *values)
    if low == high:
        return (-.55, .55), [-.5, 0, .5]
    pad = .075 * (high - low)
    bounds = (low-pad, high+pad)
    rough = (bounds[1] - bounds[0]) / 3
    unit = 10 ** math.floor(math.log10(rough))
    step = min((unit*k for k in (1, 2, 2.5, 5, 10)), key=lambda x: abs(math.log(x/rough)))
    return bounds, [k*step for k in range(math.ceil(bounds[0]/step), math.floor(bounds[1]/step)+1)]


def percent(value):
    return (f"{value:+.2f}%" if round(value, 2) else "0.00%").replace("-", "−")


def render(report, dest, stem):
    import matplotlib as mpl
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    ink, muted, rule = "#142F43", "#485E70", "#DCE4E8"
    styles = (("o", "#346DA2"), ("D", "#007B71"), ("s", "#A34E25"))
    rows = report["rows"]
    limits, ticks = scale(rows)
    preview = "SYNTHETIC LAYOUT PREVIEW" if report["synthetic"] else (
        "VALIDATION PREVIEW" if report["split"] == "validation" else "")
    width, row_height, bottom = 7.5, .437, .655
    top = bottom + len(rows) * row_height
    height = top + .625 + (.21 if preview else 0)
    with mpl.rc_context({"svg.hashsalt": "qwen4-factorial", "font.family": "DejaVu Sans",
                         "font.size": 8, "text.color": ink, "axes.unicode_minus": True}):
        fig = plt.figure(figsize=(width, height), facecolor="white")

        def text(x, y, s, **kwargs):
            fig.text(x / width, y / height, s, va="center", **kwargs)

        def line(y, color=rule):
            fig.add_artist(Line2D([.004, .996], [y / height] * 2,
                                  transform=fig.transFigure, lw=.55, color=color, zorder=-1))

        if preview:
            text(width / 2, height - .095, preview, ha="center", color=styles[-1][1], weight="bold")
        text(.045, top + .49, "Group", weight="bold", fontsize=8.9)
        text(.987, top + .13, "Prompts", ha="right", fontsize=7.7, color=muted)
        fig.add_artist(Rectangle((.004, (top - row_height) / height), .992, row_height / height,
                                 transform=fig.transFigure, facecolor="#ECF6F4", ec="none", zorder=-2))
        line(top, "#A9BBC6")
        for j, row in enumerate(rows):
            center = top - (j + .5) * row_height
            text(.045, center, row["label"], weight="bold" if not j else "normal", fontsize=7.9)
            text(.987, center, str(row["prompts"]), ha="right", color=muted, fontsize=7.7)
            line(top - (j + 1) * row_height)
        for i, (title, subtitle, series) in enumerate(PANELS):
            left = 1.12 + i * 2.138
            text(left, top + .49, title, weight="bold", fontsize=8.85)
            text(left, top + .303, subtitle, fontsize=8)
            ax = fig.add_axes((left / width, bottom / height, 1.378 / width, len(rows) * row_height / height),
                              facecolor="none")
            ax.spines[:].set_visible(False)
            ax.set_yticks([])
            ax.set_ylim(len(rows), 0)
            ax.set_xlim(*limits)
            ax.set_xticks(ticks, [f"{t:g}%".replace("-", "−") for t in ticks])
            ax.tick_params(length=0, labelsize=7.3, colors=muted, pad=3)
            for t in ticks:
                if t:
                    ax.axvline(t, color=rule, lw=.55, zorder=0)
            ax.axvline(0, color=muted, lw=.85, ls=(0, (3, 2)), zorder=1)
            for s, (edge, label) in enumerate(series):
                marker, color = styles[2 if len(series) == 1 else s]
                x = left + .04 + .805 * s
                fig.add_artist(Line2D([x / width], [(top + .123) / height], marker=marker, markersize=4.6,
                                      color=color, transform=fig.transFigure, ls="none"))
                text(x + .1, top + .123, label, fontsize=7.65, weight="bold", color=color)
                for j, row in enumerate(rows):
                    m = row["effects"][edge]
                    lo, hi = m["paired_95_pct"]
                    y = j + .5 + ((s - .5) * .404 if len(series) == 2 else 0)
                    ax.hlines(y, lo, hi, lw=1.17, color=color)
                    ax.vlines([lo, hi], y - .073, y + .073, lw=.9, color=color)
                    ax.scatter(m["change_pct"], y, marker=marker, s=20, color=color,
                               edgecolor="white", lw=.55, zorder=3)
                    text(left + 2.02, top - y * row_height, percent(m["change_pct"]),
                         fontsize=7.65, color=color, ha="right")
        line(.433, "#A9BBC6")
        text(.045, .286, "End-to-end throughput change, including prefill", weight="bold", fontsize=7.8)
        text(7.45, .286, f"{report['prompts']} prompts × {report['repeats']} trials per condition",
             ha="right", fontsize=7.8)
        text(.045, .102, f"Paired 95% intervals resample prompts within each group ({report['bootstrap_draws']:,} draws), "
             "keeping all trials and conditions together.", fontsize=7.35, color=muted)
        try:
            save_svg(fig, dest / f"{stem}.svg")
            fig.savefig(dest / f"{stem}.png", dpi=340, metadata={"Software": "Anionex"})
        finally:
            plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", nargs="?", type=Path, help="aggregate factorial.json")
    p.add_argument("--out", type=Path, default=HERE / "figures/factorial", help="output file prefix")
    p.add_argument("--clean", action="store_true")
    args = p.parse_args(argv)
    out, stem = args.out.parent, args.out.name
    if not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]*", stem):
        p.error("supply a file prefix without an extension")
    marker = f"{stem}.values.json"
    if args.clean:
        print(json.dumps(clean(out, marker, re.escape(stem) + r"\.(png|svg)")))
        return
    if not args.source:
        p.error("supply factorial.json from engine_factorial.py")
    if args.source.resolve() in {(out / f"{stem}.{ext}").resolve() for ext in ("values.json", "png", "svg")}:
        p.error("refusing to overwrite input")
    report = data(args.source)
    if (report["synthetic"] or report["split"] == "validation") and not out.resolve().is_relative_to(
            (ROOT / ".run").resolve()):
        p.error("preview figures must stay inside .run/")
    with staging(out) as tmp:
        render(report, Path(tmp), stem)
        print(json.dumps(write_outputs(out, marker, Path(tmp), report), sort_keys=True))


if __name__ == "__main__":
    main()
