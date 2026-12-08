"""Render matched 500-step validation curves and the weighted score intervals.

The release build requires all three objectives in rank-dual.json. Preview
builds use the earlier cumulative ledgers and write outside the paper by default.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re

from artifacts import HERE, ROOT, clean, save_svg, sha, staging, write_outputs


STEPS = (100, 200, 300, 400, 500)
WEIGHTS = {"zh": 60, "ja": 10, "ko": 10, "en": 10, "code": 10}
MODES = {
    "ce": ("rank-C.json", 1),
    "kl": ("rank-KL.json", 2),
    "full": ("rank-dual.json", 3),
}
ARMS = (
    ("scaleC", "runs", "CE", "ce", "ce"),
    ("KL", "kl", "Token KL", "kl", "ce"),
    ("dual", "dual", "Token + selector KL", "kl", "kl"),
)
PANELS = (("weighted", "A   Weighted score", 98), ("zh", "B   Chinese", 29),
          ("public", "C   Public validation", 28))
MARKER = "scaling.values.json"


def positive(value):
    if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
        raise ValueError("nonpositive or non-finite walk ratio")
    return value


def point(entry, step):
    g = entry["groups"]
    if (entry["step"] != step or [g[k]["prompts"] for k in ("all", "zh", "suite:public")] != [98, 29, 28]):
        raise ValueError("wrong step or validation prompt counts")
    score = positive(entry["score"])
    weighted = math.exp(sum(w * math.log(positive(g[k]["walk_proxy_ratio"]))
                            for k, w in WEIGHTS.items()) / 100)
    lo, hi = map(positive, entry["paired_95_interval"])
    if not (lo <= score <= hi and math.isclose(score, weighted, rel_tol=1e-12)):
        raise ValueError("inconsistent weighted score or paired interval")
    ratios = dict(weighted=score, zh=g["zh"]["walk_proxy_ratio"],
                  public=positive(g["suite:public"]["walk_proxy_ratio"]))
    return dict(step=step, ratios=ratios, change_pct={k: 100 * (v - 1) for k, v in ratios.items()},
                weighted_paired_95_pct=[100 * (x - 1) for x in (lo, hi)])


def data(root, mode="full"):
    filename, count = MODES[mode]
    base = root / "scale"
    sources = {}

    def record(path):
        sources[path.relative_to(root).as_posix()] = digest = sha(path)
        return digest

    def read(path):
        record(path)
        return json.loads(path.read_bytes())

    rank = read(base / filename)
    validation = rank["validation_sha256"]
    if (rank["reference"] != "incoai" or rank["split"] != "validation" or
            rank["language_weights"] != WEIGHTS or rank["draws"] != 2000 or rank["seed"] != 42 or
            not re.fullmatch("[0-9a-f]{64}", validation)):
        raise ValueError("wrong reference, validation stream, weights or bootstrap")
    entries = rank["checkpoints"]
    ref = point(entries["incoai"], 0)
    if any(v != 1 for v in ref["ratios"].values()):
        raise ValueError("IncoAI must be the unit reference")
    series, shared = [], None
    for key, folder, label, token, selector in ARMS[:count]:
        if {k for k in entries if k.startswith(key + "@")} != {f"{key}@{s}" for s in STEPS}:
            raise ValueError(f"{key} requires exactly steps 100, 200, 300, 400 and 500")
        run = base / folder / "C"
        identity = read(run / "run.json")
        run_sha = sources[(run / "run.json").relative_to(root).as_posix()]
        opts = identity["options"]
        if (identity["validation_sha256"] != validation or opts["arm"] != "C" or
                opts["steps"] != 500 or opts["anchor_budget"] != 96000 or
                opts.get("objective", "ce") != token or opts.get("selector_objective", "ce") != selector):
            raise ValueError(f"{key} validation, budget or objective mismatch")
        schedule = read(run / "schedule.json")
        raw = json.dumps(schedule, sort_keys=True, separators=(",", ":")).encode()
        digest = hashlib.sha256(raw).hexdigest()
        if len(schedule) != 500 or identity["schedule_sha256"] != digest:
            raise ValueError(f"{key} schedule digest or length mismatch")
        controls = (digest, identity["sha256"], {k: v for k, v in opts.items()
                                                if k not in ("objective", "selector_objective")})
        if shared is not None and controls != shared:
            raise ValueError("unequal schedules, model inputs or training controls")
        shared = controls
        points = []
        for step in STEPS:
            entry = entries[f"{key}@{step}"]
            if (entry["run_sha256"] != run_sha or
                    entry["sha256"] != record(run / f"step-{step:06d}" / "validation.json")):
                raise ValueError(f"rank does not match {key} run or checkpoint at step {step}")
            points.append(point(entry, step))
        series.append(dict(key=key, label=label, points=points))
    return dict(mode=mode, reference="incoai", validation_sha256=validation, schedule_sha256=digest,
                metric="100 × (fixed-continuation walk ratio to IncoAI − 1), relative change in percent",
                interval="Paired 95% bootstrap interval for the weighted score only.",
                language_weights=WEIGHTS, draws=rank["draws"], seed=rank["seed"], series=series,
                prompts={k: n for k, _, n in PANELS}, sources=sources,
                script_sha256=sha(Path(__file__)), artifacts_sha256=sha(HERE / "artifacts.py"))


def signed(value, digits=2):
    if not round(value, digits):
        return "0" if digits == 1 else "0.00"
    return f"{value:+.{digits}f}".replace("-", "−")


def render(d, dest):
    import matplotlib as mpl
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    ink, muted, rule = "#142F43", "#485E70", "#DCE4E8"
    # CE and token KL can coincide. Leave the center of the larger marker open.
    styles = (dict(color="#346DA2", marker="o", ls="-", ms=5.4, mec="#346DA2", mfc="white", mew=1.1),
              dict(color="#007B71", marker="s", ls=(0, (4, 2)), ms=3.9, mec="white", mew=.5),
              dict(color="#CB723B", marker="^", ls=(0, (1.5, 1.4)), ms=5.1, mec="white", mew=.55))
    curves = d["series"]
    values = [v for arm in curves for p in arm["points"] for v in p["change_pct"].values()]
    # One scale, always including zero and at least one point on either side.
    low, high = min(-1, min(values)), max(1, max(values))
    tick = next(x for x in (.5, 1, 2, 2.5, 5, 10, 20, 25, 50, 100) if (high - low) / x <= 5)
    ticks = [i * tick for i in range(math.floor(low / tick), math.ceil(high / tick) + 1)]
    width = 7.5
    header = .115 + len(curves) * .169
    bottom = header + .47
    height = bottom + 1.86
    with mpl.rc_context({"svg.hashsalt": "qwen4-scaling", "font.family": "DejaVu Sans",
                         "axes.unicode_minus": True, "font.size": 8, "text.color": ink}):
        fig = plt.figure(figsize=(width, height), facecolor="white")

        def label(x, y, text, **kwargs):
            fig.text(x / width, y / height, text, va="center", **kwargs)

        def line(x0, x1, y, **kwargs):
            fig.add_artist(Line2D([x0 / width, x1 / width], [y / height] * 2,
                                  transform=fig.transFigure, **kwargs))

        for i, (field, title, n) in enumerate(PANELS):
            left, span = .62 + i * 2.32, 2.13
            label(left, height - .105, title, weight="bold", fontsize=9.2)
            label(left + span, height - .105, f"n = {n}", color=muted, ha="right", fontsize=7.5)
            ax = fig.add_axes((left / width, bottom / height, span / width, 1.56 / height))
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, colors=muted, labelsize=7.5, pad=3)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color=rule, lw=.6)
            ax.axhline(0, lw=.85, ls=(0, (4, 2.5)), color=muted)
            ax.set_xticks(STEPS)
            ax.set_xlim(70, 530)
            ax.set_yticks(ticks, labels=[signed(y, 1) if i == 0 else "" for y in ticks])
            ax.set_ylim(ticks[0] - tick * .16, ticks[-1] + tick * .16)
            if i == 0:
                ax.set_ylabel("Change from IncoAI (%)", color=muted, labelpad=4, fontsize=7.8)
            if i == 1:
                ax.set_xlabel("Training step", color=muted, labelpad=3, fontsize=7.8)
            for arm, style in zip(curves, styles):
                ax.plot(STEPS, [p["change_pct"][field] for p in arm["points"]],
                        lw=1.35, **style)

        # A table keeps fifteen overlapping intervals away from the point estimates.
        line(.04, width - .04, header + .108, color="#A9BBC6", lw=.65)
        line(.04, width - .04, header - .085, color=rule, lw=.55)
        label(.07, header, "Paired 95% CI in A (%)", weight="bold", fontsize=7.6)
        columns = [2.29 + i * 1.155 for i in range(5)]
        for x, step in zip(columns, STEPS):
            label(x, header, f"Step {step}", ha="center", weight="bold", fontsize=7.6)
        for j, (arm, style) in enumerate(zip(curves, styles)):
            y = header - (j + 1) * .169
            line(.075, .39, y, color=style["color"], lw=1.35, ls=style["ls"])
            line(.2325, .2325, y, markevery=[0], **style)
            label(.46, y, arm["label"], fontsize=7.6)
            for x, pt in zip(columns, arm["points"]):
                lo, hi = pt["weighted_paired_95_pct"]
                label(x, y, f"[{signed(lo)}, {signed(hi)}]", ha="center", fontsize=7.6)
        try:
            save_svg(fig, dest / "scaling.svg")
            fig.savefig(dest / "scaling.png", dpi=340, metadata={"Software": "Anionex"})
        finally:
            plt.close(fig)


def main(argv=None, root=ROOT / "evidence"):
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--preview-ce", dest="mode", action="store_const", const="ce")
    group.add_argument("--preview-kl", dest="mode", action="store_const", const="kl")
    p.set_defaults(mode="full")
    p.add_argument("--out", type=Path)
    p.add_argument("--clean", action="store_true")
    a = p.parse_args(argv)
    out = a.out or (HERE / "figures" if a.mode == "full" else ROOT / f".run/report-scaling-{a.mode}")
    if a.mode != "full" and out.resolve() == (HERE / "figures").resolve():
        p.error("preview builds need a separate output directory")
    if a.clean:
        print(json.dumps(clean(out, MARKER, r"scaling\.(png|svg)")))
        return
    d = data(root, a.mode)
    with staging(out) as tmp:
        render(d, Path(tmp))
        print(json.dumps(write_outputs(out, MARKER, Path(tmp), d), sort_keys=True))


if __name__ == "__main__":
    main()
