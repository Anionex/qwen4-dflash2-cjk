"""Plot per-verification acceptance-length mismatches on paired validation prefixes.

Read only comparison.json and summary.json from the supplied live-val128 directory.
The displayed denominator is the number of comparable live verifications. The
paired bootstrap preserves all verifications of a prompt in both feature paths.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import random

from artifacts import HERE, ROOT, clean, save_svg, sha, staging, write_outputs


SOURCE = ROOT / "evidence/live-val128"
MARKER = "replay.values.json"
LANGS = {"zh": "Chinese", "ja": "Japanese", "ko": "Korean", "en": "English", "code": "Code"}
PROMPTS = {"zh": 29, "ja": 17, "ko": 17, "en": 18, "code": 17}
DRAWS, SEED = 10000, 42


def checked(condition, message):
    if not condition:
        raise ValueError(message)


def index(record):
    rows = {r["id"]: r for r in record["rows"]}
    checked(len(rows) == len(record["rows"]), "duplicate validation prompt")
    checked(Counter(r["lang"] for r in rows.values()) == PROMPTS, "incomplete validation strata")
    for field in ("tokens", "live_verifies", "compared_slots", "different_accept_lengths"):
        values = [r[field] for r in rows.values()]
        checked(all(type(n) is int and n >= 0 for n in values)
                and sum(values) == record["totals"][field], f"inconsistent {field} counts")
    for r in rows.values():
        n = r["live_verifies"]
        checked(0 < n <= r["tokens"] and r["different_accept_lengths"] <= n
                and n <= r["compared_slots"] <= 7 * n, "impossible comparable verification counts")
    return rows


def counts(rows):
    checks, live, replay = map(sum, zip(*rows))
    return dict(prompts=len(rows), checks=checks, live_mismatches=live, replay_mismatches=replay,
                live_pct=100 * live / checks, replay_pct=100 * replay / checks,
                difference_pp=100 * (replay - live) / checks,
                more_on_replay=sum(r > l for _, l, r in rows),
                fewer_on_replay=sum(r < l for _, l, r in rows),
                equal_counts=sum(r == l for _, l, r in rows))


def paired_interval(strata):
    """Percentile interval for the pooled rate difference, with prompts as clusters."""
    rng = random.Random(SEED)
    diffs = []
    for _ in range(DRAWS):
        draw = (row for cell in strata for row in rng.choices(cell, k=len(cell)))
        checks, live, replay = map(sum, zip(*draw))
        diffs.append(100 * (replay - live) / checks)
    diffs.sort()
    return [diffs[int(p * (DRAWS - 1))] for p in (.025, .975)]


def data(source):
    paths = [source / name for name in ("comparison.json", "summary.json")]
    comparison, summary = [json.loads(path.read_bytes()) for path in paths]
    observed, rebuilt = (comparison[k] for k in ("live_features", "replayed_features"))
    a, b = index(observed), index(rebuilt)
    checked(a.keys() == b.keys() and observed["shared"]["validation_sha256"] ==
            rebuilt["shared"]["validation_sha256"], "different validation streams")
    checked(len(a) == summary["rows"] == summary["usable"], "incomplete prompt coverage")
    checked(observed["totals"]["tokens"] == summary["assistant_tokens"]
            and summary["assistant_tokens"] + summary["unfed_tail_tokens"] == summary["output_tokens"],
            "inconsistent aligned token counts")
    cells = {k: [] for k in LANGS}
    for uid in sorted(a):
        left, right = a[uid], b[uid]
        checked(all(left[k] == right[k] for k in ("lang", "tokens", "live_verifies", "compared_slots")),
                "unaligned per-prompt denominators")
        cells[left["lang"]].append((left["live_verifies"], left["different_accept_lengths"],
                                   right["different_accept_lengths"]))
    overall = counts([row for cell in cells.values() for row in cell])
    checked(type(summary["verified_blocks"]) is int and overall["checks"] <= summary["verified_blocks"],
            "comparable verifications exceed recorded blocks")
    overall["paired_95_pp"] = paired_interval(list(cells.values()))
    return dict(split="validation", recorded_blocks=summary["verified_blocks"], overall=overall,
                groups={lang: counts(cell) for lang, cell in cells.items()},
                unit="Acceptance-length mismatches per comparable live verification, expressed as a percent.",
                contrast="Full-sequence replay minus live capture, in percentage points.",
                bootstrap=dict(draws=DRAWS, seed=SEED, strata=list(LANGS),
                               method="Within each group, sample paired prompts with replacement in sorted ID "
                                      "order. Pool their counts, then divide by the resampled total checks.",
                               quantiles="Sorted differences at zero-based floor((draws - 1) × p), "
                                         "p = 0.025 and 0.975."),
                sources={p.name: sha(p) for p in paths}, script_sha256=sha(Path(__file__)),
                artifacts_sha256=sha(HERE / "artifacts.py"))


def render(d, dest):
    import matplotlib as mpl
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    ink, muted, rule = "#142F43", "#485E70", "#DCE4E8"
    live, replay = "#007B71", "#CB723B"
    width, height = 3.35, 2.46
    bottom, row = .64, .212
    top = bottom + row * len(LANGS)
    total, groups = d["overall"], d["groups"]
    largest = max(group[field] for group in groups.values() for field in ("live_pct", "replay_pct"))
    upper = next(v for v in (5, 10, 20, 40, 60, 80, 100) if largest <= v)
    with mpl.rc_context({"svg.hashsalt": "qwen4-replay", "font.family": "DejaVu Sans",
                         "font.size": 7.5, "text.color": ink, "axes.unicode_minus": True}):
        fig = plt.figure(figsize=(width, height), facecolor="white")

        def text(x, y, s, **kwargs):
            fig.text(x / width, y / height, s, va="center", **kwargs)

        def rule_at(y):
            fig.add_artist(Line2D([.006, .994], [y / height] * 2, transform=fig.transFigure,
                                  color="#A9BBC6", lw=.65))

        for x, field, label, color, marker in ((.05, "live", "Live capture", live, "o"),
                                               (1.74, "replay", "Full replay", replay, "s")):
            fig.add_artist(Line2D([(x + .046) / width], [2.335 / height], transform=fig.transFigure,
                                  marker=marker, color=color, markersize=4.9, ls="none"))
            text(x + .153, 2.335, label, weight="bold", fontsize=8.3)
            text(x, 2.112, f"{total[field + '_pct']:.2f}%", weight="bold", fontsize=10.2)
            text(x + 1.55, 2.112, f"{total[field + '_mismatches']:,} / {total['checks']:,}",
                 ha="right", color=muted, fontsize=7.45)
        rule_at(1.944)
        text(.032, 1.819, "Group", fontsize=7.55, weight="bold")
        text(1.04, 1.819, "Checks", fontsize=7.55, ha="right", weight="bold")
        text(2.231, 1.819, "Acceptance-length mismatch rate", weight="bold", ha="center", fontsize=7.3)
        ax = fig.add_axes((1.12 / width, bottom / height, 2.18 / width, (top - bottom) / height))
        ax.spines[:].set_visible(False)
        ax.set_ylim(len(LANGS), 0)
        ax.set_xlim(-.055 * upper, 1.07 * upper)
        ax.set_yticks([])
        ticks = [i * upper / 4 for i in range(5)]
        ax.set_xticks(ticks, labels=[f"{x:g}%" for x in ticks])
        ax.tick_params(length=0, labelsize=7.1, pad=2.2, colors=muted)
        ax.grid(axis="x", color=rule, lw=.6)
        ax.set_axisbelow(True)
        for i, (lang, label) in enumerate(LANGS.items()):
            g, y = groups[lang], i + .5
            text(.032, top - y * row, label, fontsize=7.6)
            text(1.04, top - y * row, f"{g['checks']:,}", ha="right", color=muted, fontsize=7.5)
            ax.hlines(y, g["live_pct"], g["replay_pct"], lw=1.3, color="#91A7B2")
            for field, color, marker in (("live_pct", live, "o"), ("replay_pct", replay, "s")):
                ax.scatter(g[field], y, marker=marker, color=color, s=24,
                           edgecolor="white", lw=.6, zorder=3)
        rule_at(.427)
        lo, hi = total["paired_95_pp"]
        text(.032, .276, "Replay − live", fontsize=7.9, weight="bold")
        text(1.607, .276, f"{total['difference_pp']:+.2f} pp", weight="bold", ha="center", fontsize=8.4)
        text(3.313, .276, f"[{lo:.2f}, {hi:.2f}]", ha="right", fontsize=8.1)
        text(width / 2, .099, f"Paired 95% bootstrap interval over {total['prompts']} validation prompts",
             ha="center", color=muted, fontsize=7.1)
        try:
            save_svg(fig, dest / "replay.svg")
            fig.savefig(dest / "replay.png", dpi=360, metadata={"Software": "Anionex"})
        finally:
            plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=SOURCE, help="directory with both paired validation ledgers")
    p.add_argument("--out", type=Path, default=HERE / "figures")
    p.add_argument("--clean", action="store_true")
    a = p.parse_args(argv)
    if a.clean:
        print(json.dumps(clean(a.out, MARKER, r"replay\.(png|svg)")))
        return
    if a.source.resolve() != SOURCE.resolve() and a.out.resolve() == (HERE / "figures").resolve():
        p.error("use a separate preview directory for non-release input")
    d = data(a.source)
    with staging(a.out) as tmp:
        render(d, Path(tmp))
        print(json.dumps(write_outputs(a.out, MARKER, Path(tmp), d), sort_keys=True))


if __name__ == "__main__":
    main()
