"""Plot aggregate estimates and observed repeat ranges from audited data."""
import argparse
import csv
import io
import json
import math
from pathlib import Path
import re
import statistics

from artifacts import clean, safe_text, sha, staging, write_outputs

LANGS = {"zh": "Chinese", "ja": "Japanese", "ko": "Korean", "en": "English", "code": "Code", "all": "Overall"}
MODES = {"ar": "No draft", "mtp": "MTP", "dmtp": "DMTP", "original": "RadixArk", "incoai": "IncoAI",
         "candidate": "CJK", "tc": "TC", "onpolicy": "On-policy"}
PALETTE = ["#606E84", "#8955A7", "#B85A1F", "#3374AC", "#037D72", "#AE3A59", "#80700A", "#405A42"]
SYMBOLS = ["o", "s", "^", "D", "P", "v", "X", "h"]
DEFAULT_ORDER = ("ar", "mtp", "original", "incoai", "candidate", "dmtp", "tc", "onpolicy")


def number(x):
    if x is None or isinstance(x, bool) or not math.isfinite(float(x)):
        raise ValueError("missing or non-finite metric, select only applicable modes")
    return float(x)


def tidy(rows, metric):
    grid = {}
    for row in rows:
        raw = [row[key] for key in ("lang", "mode", "trial")]
        if any(v is None or not str(v).strip() for v in raw):
            raise ValueError("empty group, mode or trial")
        group, mode, trial = map(str, raw)
        point = grid.setdefault(group, {}).setdefault(mode, {})
        if trial in point:
            raise ValueError("duplicate group, mode and trial")
        point[trial] = number(row[metric])
    return grid


def read_series(source, metric, groups=None, modes=None, relative=None):
    data = source.read_text(encoding="utf-8-sig")
    if source.suffix.lower() == ".tsv":
        data = list(csv.DictReader(io.StringIO(data), delimiter="\t"))
    elif source.suffix.lower() == ".json":
        data = json.loads(data)
    else:
        raise ValueError("expected TSV or JSON")
    native = isinstance(data, dict) and "groups" in data
    if native:
        if data.get("audit_only"):
            raise ValueError("audit data cannot be used as timing evidence")
        full = data["groups"]
        mac = "metrics" not in next(iter(full.values()))
        grid = {g.removeprefix("lang/") if mac else g: row if mac else row["metrics"]
                for g, row in full.items()}
        center = "pooled"
    else:
        grid = tidy(data, metric)
        center = "mean of trial aggregates"
    if not grid:
        raise ValueError("empty input")
    groups = groups or ([g for g in LANGS if g in grid and g != "all"] or list(grid))
    modes = modes or list(grid[groups[0]])
    if len(modes) != len(set(modes)) or len(groups) != len(set(groups)):
        raise ValueError("duplicate group or mode selection")
    if not 1 <= len(modes) <= len(PALETTE) or not 1 <= len(groups) <= 16:
        raise ValueError("select 1 to 8 modes and 1 to 16 groups")
    for name in [*groups, *modes]:
        if not re.fullmatch(r"[\w /.:+%-]{1,42}", safe_text(name)):
            raise ValueError("unsupported or excessively long group or mode label")
    cells, trials = [], None
    for group in groups:
        def extract(mode):
            obj = grid[group][mode]
            if native:
                seq = obj["runs" if mac else "trials"]
                values = {str(i+1): number(row[metric]) for i, row in enumerate(seq)}
                estimate = number((obj["pooled"] if mac else obj)[metric])
            else:
                values = obj
                estimate = statistics.mean(values.values())
            if not values:
                raise ValueError("no trials")
            return estimate, values

        if relative:
            base, reference = extract(relative)
            if base <= 0 or min(reference.values()) <= 0:
                raise ValueError("relative comparison requires positive baseline")
        for mode in modes:
            estimate, values = extract(mode)
            if trials is None:
                trials = sorted(values)
            if sorted(values) != trials or (relative and sorted(reference) != trials):
                raise ValueError("unbalanced trials")
            if relative:
                estimate = 100 * (estimate / base - 1)
                values = {k: 100 * (v / reference[k] - 1) for k, v in values.items()}
            cells.append(dict(group=group, mode=mode, center=estimate, trials=values,
                              minimum=min(values.values()), maximum=max(values.values())))
    return dict(input_sha256=sha(source), metric=metric, estimator=center, relative_to=relative,
                groups=groups, modes=modes, trial_count=len(trials), cells=cells)


def render(spec, dest):
    import matplotlib as mpl
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    mpl.rcParams.update({"svg.hashsalt": "qwen4-dflash2-cjk", "svg.fonttype": "path",
                         "font.family": "DejaVu Sans", "text.parse_math": False,
                         "text.color": "#172E44", "axes.unicode_minus": False})
    groups, modes = spec["groups"], spec["modes"]
    n, k = len(groups), len(modes)
    # Maintain each published baseline's color and shape when a panel omits a mode.
    available = iter(i for i, mode in enumerate(DEFAULT_ORDER) if mode not in modes)
    slots = [DEFAULT_ORDER.index(m) if m in DEFAULT_ORDER else next(available) for m in modes]
    step = k + 1.15
    height = max(3.25, 1.83 + 0.218 * n * step + 0.26 * ((k-1)//4))
    fig = plt.figure(figsize=(9.6, height), facecolor="white")
    # Reserve fixed physical space for the title, legend, footnote and value column.
    top = 1.01 + 0.26 * ((k-1)//4)
    left = max(1.35, .087 * max(len(LANGS.get(g, g)) for g in groups) + .3)
    ax = fig.add_axes((left/9.6, .64/height, 1-(left+.98)/9.6, 1-(top+.64)/height))
    ax.set_ylim(n*step-.55, -.65)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, min_n_ticks=3))
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#DBE3EA", lw=.65)
    ax.tick_params(axis="both", length=0, colors="#405568", labelsize=9, pad=8)
    ax.set_yticks([i*step + (k-1)/2 for i in range(n)], [LANGS.get(g, g) for g in groups],
                  fontweight="bold", color="#1F3E55")
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i in range(1, n):
        ax.axhline(i*step-1.075, color="#CCD8E0", lw=.65, zorder=0)
    if spec["relative_to"] is not None:
        ax.axvline(0, color="#738698", lw=1.05, ls="--")
    for i, cell in enumerate(spec["cells"]):
        j, m = divmod(i, k)
        y, color = j*step+m, PALETTE[slots[m]]
        ax.plot([cell["minimum"], cell["maximum"]], [y, y], color=color, lw=2, solid_capstyle="round")
        ax.scatter(cell["center"], y, marker=SYMBOLS[slots[m]], color=color, s=40,
                   linewidths=.65, edgecolors="white", zorder=4)
        fmt = "+.2f" if spec["relative_to"] else ".2f"
        ax.text(1.105, y, format(cell["center"], fmt), ha="right", va="center",
                transform=ax.get_yaxis_transform(), fontsize=8.7, color=color, fontweight="bold")
    ax.margins(x=.065)
    title = fig.text(.022, 1-.12/height, spec["title"], fontsize=15, weight="bold", va="top")
    unit = fig.text(.974, 1-.16/height, spec["unit"], fontsize=10, color="#405568", va="top", ha="right")
    handles = [Line2D([0], [0], marker=SYMBOLS[slots[i]], color=PALETTE[slots[i]], ls="none", ms=6.5,
                      label=MODES.get(m, m)) for i, m in enumerate(modes)]
    legend = fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.018, 1-.42/height),
                        ncol=min(k, 4), handletextpad=.35, columnspacing=1.7,
                        frameon=False, borderaxespad=0, fontsize=9.5)
    count = spec["trial_count"]
    note = "Pooled estimate" if spec["estimator"] == "pooled" else "Mean of trial aggregates"
    if spec["relative_to"]:
        note += " relative to " + MODES.get(spec["relative_to"], spec["relative_to"])
    note += f"    /    Range across {count} trials" if count > 1 else "    /    Single trial"
    fig.text(.022, .10/height, note, color="#536679", fontsize=9, va="bottom")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    if title.get_window_extent(renderer).x1 + 15 > unit.get_window_extent(renderer).x0:
        raise ValueError("chart title overlaps units, shorten the title")
    artists = [legend, *fig.texts, *ax.texts, *ax.get_yticklabels(), *ax.get_xticklabels()]
    for art in artists:
        box = art.get_window_extent(renderer)
        if art in ax.get_xticklabels() and not ax.bbox.x0 <= box.x0 + box.width/2 <= ax.bbox.x1:
            continue
        if box.x0 < 0 or box.y0 < 0 or box.x1 > fig.bbox.x1 or box.y1 > fig.bbox.y1:
            raise ValueError("chart text exceeds bounds, shorten labels or split the plot")
    fig.savefig(dest.with_suffix(".svg"), metadata={"Date": None, "Creator": "Qwen4 DFlash2 CJK"})
    fig.savefig(dest.with_suffix(".png"), dpi=220, metadata={"Software": "Qwen4 DFlash2 CJK"})
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, nargs="?")
    p.add_argument("--metric", help="metric column, defaults to tokens_s")
    p.add_argument("--title")
    p.add_argument("--unit")
    p.add_argument("--groups", nargs="+")
    p.add_argument("--modes", nargs="+")
    p.add_argument("--relative", help="paired percent change against this mode")
    p.add_argument("--out", type=Path, required=True, help="output stem, without a suffix")
    p.add_argument("--clean", action="store_true")
    p.add_argument("--replay", type=Path, help="redraw a saved .values.json and verify both image hashes")
    a = p.parse_args()
    out, stem = a.out.parent, a.out.name
    if not re.fullmatch(r"[A-Za-z0-9_-]+", stem):
        p.error("--out requires a simple stem without a suffix")
    marker = stem + ".values.json"
    if a.clean:
        print(json.dumps({"removed": clean(out, marker, re.escape(stem)+r"\.(svg|png)")}))
        return
    if a.replay and any((a.input, a.metric, a.title, a.unit, a.relative, a.modes, a.groups)):
        p.error("--replay takes the saved plot settings")
    if not a.replay and (not a.input or not a.title or (not a.unit and not a.relative)):
        p.error("provide INPUT, --title, and --unit (or --relative)")
    try:
        if a.replay:
            spec = json.loads(safe_text(a.replay.read_text(encoding="utf-8")))
            if spec.pop("tool") != "qwen4-dflash2-cjk/report":
                raise ValueError("unknown plot manifest")
            expected = {Path(k).suffix: v for k, v in spec.pop("files").items()}
        else:
            spec = read_series(a.input, safe_text(a.metric or "tokens_s"), a.groups, a.modes, a.relative)
            spec.update(title=safe_text(a.title), unit="% change" if a.relative else safe_text(a.unit))
        with staging(out) as tmp:
            render(spec, Path(tmp) / stem)
            if a.replay and {f.suffix: sha(f) for f in Path(tmp).iterdir()} != expected:
                raise ValueError("plot bytes changed, check versions and source values")
            files = write_outputs(out, marker, Path(tmp), spec)
        print(json.dumps({"status": "ok", "points": len(spec["cells"]), "files": files}))
    except (KeyError, ValueError, TypeError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
