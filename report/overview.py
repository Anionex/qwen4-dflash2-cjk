"""Build the README throughput comparison from scripts/results.py's results.json.

    python report/overview.py path/to/results.json [--server-package NAME] [--mac-suite main]
    python report/overview.py path/to/results.json --mobile
    python report/overview.py --clean [--mobile]

Each panel uses one complete greedy test study. All measured modes appear in
descending Chinese throughput order, with independent zero-based speed axes.
"""
import argparse
import json
import math
from pathlib import Path
import re

from artifacts import HERE, ROOT, clean, safe_text, save_svg, sha, staging, write_outputs


MODEL_LOCK = ROOT / "configs/models.lock.json"
MAC_TARGET = "Qwen4-35B-A3B-Hybrid-Q4-MLX"
LANGS = {"zh": "Chinese", "ja": "Japanese", "ko": "Korean", "en": "English", "code": "Code"}
NAMES = {"ar": "AR · no draft", "mtp": "Native MTP", "original": "Original DFlash2",
         "incoai": "IncoAI", "candidate": "DFlash2-CJK", "cjk": "DFlash2-CJK", "tc": "TC v1",
         "onpolicy": "OnPolicy", "be": "BE", "dmtp": "DMTP", "dmtpft": "DMTP FT",
         "heretic": "Heretic FT2", "euro": "EuroPolyglot",
         "frost": "Cyber-Frost", "swift": "Swiftfly", "eight": "8-layer", "loop": "Loop",
         "loop3": "Loop T3"}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def positive(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def digest(s):
    require(isinstance(s, str) and re.fullmatch("[0-9a-f]{64}", s), "invalid evidence digest")
    return s


def group(study, name):
    mac = study["platform"] == "mac"
    key = "lang/" + name if mac and name != "all" else name
    raw = study["groups"][key]
    metrics = raw["metrics"]
    require(set(metrics) == set(study["modes"]), "incomplete or undeclared modes in " + key)
    counts = set()
    values = {}
    for mode, m in metrics.items():
        n, calls, trials, tokens = [m[k] for k in ("prompts", "requests", "trials", "outputs")]
        require(all(type(x) is int and x > 0 for x in (n, calls, trials, tokens))
                and calls == n * trials and calls <= tokens <= calls * study["params"]["max_new_tokens"],
                "invalid prompt, repetition or output count")
        counts.add((n, trials))
        rate, seconds = m["tokens_s"], m["seconds"]
        require(positive(rate) and positive(seconds) and math.isclose(rate, tokens / seconds, rel_tol=1e-9),
                "expected pooled end-to-end throughput")
        values[mode] = dict(outputs=tokens, seconds=seconds, tokens_s=rate)
    require(len(counts) == 1, "mismatched prompt or repeat counts")
    n, trials = counts.pop()
    focus = study["candidate"]
    change = 100 * (values[focus]["tokens_s"] / values["incoai"]["tokens_s"] - 1)
    pair = raw["candidate_vs"]["incoai"]
    # Mac paired times are rounded to nanoseconds before resampling.
    require(math.isclose(change, pair["speed_delta_pct"], abs_tol=1e-5), "inconsistent IncoAI contrast")
    ci = pair["speedup_ci95"]
    if ci is not None:
        require(len(ci) == 2 and all(positive(x) for x in ci) and ci[0] <= ci[1],
                "invalid paired speed interval")
        ci = [100 * (x - 1) for x in ci]
    return dict(prompts=n, trials=trials, modes=values, change_pct=change, paired_95_pct=ci)


def panel(study, teacher):
    mac = study["platform"] == "mac"
    modes, params = study["modes"], study["params"]
    candidate = "cjk" if mac else "candidate"
    require(study["candidate"] == candidate and study["baseline"] == "ar"
            and {"ar", "original", "incoai", candidate} <= set(modes)
            and len(modes) == len(set(modes)), "missing reference or release draft")
    require(not study["settings_differences"] and params["temperature"] == 0
            and type(params["max_new_tokens"]) is int and params["max_new_tokens"] > 0
            and study["stopping"] in {"natural_eos_or_cap", "fixed_length"}, "incomparable settings")
    require(study["target"] == (MAC_TARGET if mac else teacher)
            and (mac or study["ar_settings"]["max_running_requests"] == 1), "wrong target or concurrency")
    require(all(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", m) for m in modes), "invalid mode alias")
    labels = {k: safe_text(NAMES.get(k.lower(), k)) for k in modes}
    require(len(set(labels.values())) == len(modes), "ambiguous mode labels")
    groups = {k: group(study, k) for k in LANGS}
    overall = group(study, "all")
    require(all(v["trials"] == overall["trials"] for v in groups.values())
            and sum(v["prompts"] for v in groups.values()) == overall["prompts"], "incomplete language grid")
    for m, total in overall["modes"].items():
        for field in ("outputs", "seconds"):
            require(math.isclose(sum(v["modes"][m][field] for v in groups.values()), total[field],
                                 rel_tol=1e-9), "language totals differ from full study")
    order = sorted(modes, key=lambda k: (-groups["zh"]["modes"][k]["tokens_s"], k))
    hardware = safe_text(study["hardware"])
    require(re.fullmatch(r"[a-zA-Z0-9 .()_+-]+", hardware), "invalid device label")
    timing = ("Splash cold request through end, excluding external MTP reset." if mac else
              "Wall time around the SGLang Engine.generate call on tokenized inputs.")
    return dict(platform=study["platform"], package=safe_text(study["package"]), suite=study.get("suite"),
                target=study["target"], hardware=hardware, candidate=candidate, labels=labels,
                context_limit=study["context_limit"], max_new_tokens=params["max_new_tokens"],
                stopping=study["stopping"], timing=timing, prompts=overall["prompts"],
                draws=study["draws"], candidate_sha256=digest(study["candidate_sha256"]),
                report_sha256=digest(study["report"]["sha256"]), groups=groups, order=order)


def data(path, server_package=None, mac_suite="main"):
    raw = json.loads(path.read_bytes())
    require(raw["schema"] == "qwen4-dflash2-cjk/results-v1", "unknown results schema")
    teacher = json.loads(MODEL_LOCK.read_bytes())["teacher"]["revision"]
    timed = [s for s in raw["studies"] if s["phase"] == "greedy" and s["split"] == "test"]
    servers = [s for s in timed if s["platform"] == "server" and
               (server_package is None or s["package"] == server_package)]
    macs = [s for s in timed if s["platform"] == "mac" and s["suite"] == mac_suite]
    require(len(servers) == 1, "need one greedy server test study, select --server-package if ambiguous")
    require(len(macs) == 1, "need one matching greedy Mac test study")
    panels = [panel(s, teacher) for s in (servers[0], macs[0])]
    require(panels[0]["candidate_sha256"] == panels[1]["candidate_sha256"], "different release weights")
    return dict(synthetic=raw.get("synthetic", False) is True, split="test", phase="greedy", panels=panels,
                metric="Pooled output tokens per engine second, including prefill. Independent device scales.",
                contrast="DFlash2-CJK vs. IncoAI in each group. Prompt-paired 95% bootstrap intervals.",
                results_sha256=sha(path), model_lock_sha256=sha(MODEL_LOCK),
                script_sha256=sha(Path(__file__)), artifacts_sha256=sha(HERE / "artifacts.py"))


def pct(x):
    return (f"{x:+.2f}%" if round(x, 2) else "0.00%").replace("-", "−")


def axis(peak):
    unit = 10 ** math.floor(math.log10(peak / 4))
    step = next(x * unit for x in (1, 2, 2.5, 5, 10) if x * unit >= peak / 4)
    return [i * step for i in range(math.ceil(peak / step) + 1)]


def render(d, dest, stem):
    import matplotlib as mpl
    from matplotlib import pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.lines import Line2D
    from matplotlib.textpath import TextToPath

    ink, muted, rule = "#142F43", "#485E70", "#D8E3E9"
    accent, blue, negative = "#007B71", "#346DA2", "#A44D22"
    mobile = d["layout"] == "stacked"
    width = 6.7 if mobile else 13.4
    counts = [len(p["order"]) for p in d["panels"]]
    if mobile:
        heights = [4.16 + max(1.55, .283 * n) for n in counts]
        offsets = [.23, .23 + heights[0] - 1.402]
        canvas = offsets[1] + heights[1] + .23
    else:
        canvas = 6.7 + .19 * max(0, max(counts) - 11)
        heights, offsets = [canvas, canvas], [0, 0]
    offset = 0
    watermark = .38 if d["synthetic"] else 0
    full = canvas + watermark
    with mpl.rc_context({"svg.hashsalt": "qwen4-overview", "font.family": "DejaVu Sans",
                         "font.size": 11, "text.color": ink, "axes.unicode_minus": True}):
        fig = plt.figure(figsize=(width, full), facecolor="white")
        ruler = TextToPath()

        def text(x, y, s, size=11, color=ink, weight="normal", align="left", fit=None):
            if fit:
                length = ruler.get_text_width_height_descent(s, FontProperties(size=size, weight=weight), False)[0]
                size = min(size, 72 * fit * size / length)
            fig.text(x / width, (canvas - offset - y) / full, s, va="center", ha=align, fontsize=size,
                     color=color, weight=weight)

        def line(x0, y0, x1, y1, color=rule, lw=.95):
            fig.add_artist(Line2D([x0 / width, x1 / width], [(canvas-offset-y0)/full, (canvas-offset-y1)/full],
                                  color=color, lw=lw, transform=fig.transFigure))

        if d["synthetic"]:
            text(width / 2, -.171, "SYNTHETIC PREVIEW   ·   ILLUSTRATIVE VALUES ONLY", 15,
                 negative, "bold", "center", fit=width - .5)
        text(.255, .315, "Chinese generation throughput", 22.2, ink, "bold", fit=width - .51)
        if mobile:
            text(.27, .686, "Qwen4-35B-A3B   ·   End-to-end output tokens/s   ·   Prefill included",
                 11.4, muted, fit=6.18)
            text(.27, .96, "Greedy decoding   ·   Single request   ·   Independent scales by device",
                 11.4, muted, fit=6.18)
        else:
            text(13.135, .325, "Qwen4-35B-A3B", 15, muted, "bold", "right")
            text(.27, .708, "End-to-end output tokens/s   ·   Prefill included   ·   Greedy decoding   ·   Single request",
                 11.5, muted)
            text(13.135, .708, "Independent scales by device", 11.4, ink, "bold", "right")
            line(width / 2, 1.12, width / 2, canvas - .515)
        for j, p in enumerate(d["panels"]):
            height, offset = heights[j], offsets[j]
            left, span = .27 + (0 if mobile else j * 6.665), 6.195
            right = left + span
            line(left, .937, right, .937, "#B8CDD5", 1.1)
            mac = p["platform"] == "mac"
            zh, own = p["groups"]["zh"], p["candidate"]
            value = zh["modes"][own]["tokens_s"]
            label = "Mac  ·  Hybrid Q4" if mac else "Server  ·  NVFP4"
            hw = p["hardware"].removeprefix("NVIDIA ").removesuffix(" Server Edition")
            engine = "Splash" if mac else "SGLang"
            scope = {"main": "main", "public": "public"}.get(p["suite"], "test")
            text(left, 1.245, label, 16.9, ink, "bold")
            text(right, 1.245, f"DFlash2-CJK   {value:.2f}", 16.4, accent, "bold", "right", fit=3.00)
            text(left, 1.588, f"{hw}  ·  {engine}", 11.5, ink, fit=3.45)
            text(right, 1.588, f"{zh['prompts']} Chinese prompts × {zh['trials']} trials",
                 11.45, ink, align="right", fit=2.63)
            limit = p["max_new_tokens"]
            stop = f"up to {limit} tokens" if p["stopping"] == "natural_eos_or_cap" else f"fixed {limit} tokens"
            clock = "Cold request to end" if mac else "Engine.generate call"
            text(left, 1.863, f"{clock}  ·  {p['context_limit']:,} context  ·  {stop}", 10.6, muted, fit=4.79)
            text(right, 1.863, f"{p['prompts']} {scope} prompts", 10.55, muted, align="right", fit=1.38)

            order = p["order"]
            ticks = axis(zh["modes"][order[0]]["tokens_s"])
            y0, y1 = 2.055, height - 2.105
            plot_height = y1 - y0
            ax = fig.add_axes(((left + 1.53) / width, (canvas - offset - y1) / full, (span - 2.27) / width,
                               plot_height / full), facecolor="none")
            ax.set_xlim(0, ticks[-1])
            ax.set_ylim(len(order) - .5, -.5)
            ax.set_xticks(ticks, labels=[f"{v:g}" for v in ticks])
            ax.set_yticks([])
            ax.tick_params(length=0, labelsize=9.5, colors=muted, pad=3)
            ax.spines[:].set_visible(False)
            ax.grid(axis="x", lw=.7, color=rule)
            ax.set_axisbelow(True)
            row = plot_height / len(order)
            for i, mode in enumerate(order):
                rate = zh["modes"][mode]["tokens_s"]
                color = accent if mode == own else blue if mode == "incoai" else "#93ADBF"
                ax.barh(i, rate, height=min(.58, .192 / row), color=color, edgecolor="none")
                weight = "bold" if mode in (own, "incoai") else "normal"
                fg = accent if mode == own else ink
                y = y0 + (i + .5) * row
                text(left, y, p["labels"][mode], min(11.55, 52 * row), fg, weight, fit=1.445)
                text(right, y, f"{rate:.2f}", min(11.6, 52 * row), fg, weight, "right", fit=.69)

            ci = zh["paired_95_pct"]
            interval = (f"Chinese paired 95% CI   [{pct(ci[0])}, {pct(ci[1])}]" if ci is not None
                        else "Chinese paired interval unavailable")
            text(left, height - 1.634, "DFlash2-CJK vs. IncoAI", 11.35, ink, "bold")
            text(right, height - 1.634, interval, 10.3, muted, align="right", fit=3.94)
            line(left, height - 1.421, right, height - 1.421)
            for i, (lang, name) in enumerate(LANGS.items()):
                g = p["groups"][lang]
                center = left + span * (i + .5) / len(LANGS)
                change = g["change_pct"]
                tone = accent if change > 0 else negative if change < 0 else ink
                text(center, height - 1.205, name, 10.85, ink, align="center")
                text(center, height - .927, pct(change), 12.6, tone, "bold", "center", fit=1.15)
                text(center, height - .691, f"n = {g['prompts']}", 9.7, muted, align="center")
        line(.27, height - .465, width - .27, height - .465, "#B8CDD5")
        if mobile:
            text(.27, height - .251, "Both timers exclude model startup and tokenization.", 10.5, muted)
            text(.27, height - .004, "Mac excludes external MTP reset.   ·   n = prompts per group", 10.5, muted)
        else:
            text(.27, height - .224, "Both timers exclude model startup and tokenization. Mac timing also excludes the external MTP reset.",
                 10.35, muted)
            text(13.135, height - .224, "n = prompts per group", 10.35, muted, align="right")
        try:
            save_svg(fig, dest / (stem + ".svg"))
            fig.savefig(dest / (stem + ".png"), dpi=180, metadata={"Software": "Anionex"})
        finally:
            plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results", nargs="?", type=Path)
    p.add_argument("--server-package", help="exact package value in the server study")
    p.add_argument("--mac-suite", choices=("main", "public"), default="main")
    p.add_argument("--mobile", action="store_true", help="stack the same two studies in overview-mobile.*")
    p.add_argument("--out", type=Path, default=HERE / "figures")
    p.add_argument("--clean", action="store_true")
    args = p.parse_args(argv)
    stem = "overview-mobile" if args.mobile else "overview"
    marker = stem + ".values.json"
    if args.clean:
        print(json.dumps(clean(args.out, marker, stem + r"\.(png|svg)")))
        return
    if not args.results:
        p.error("supply results.json from scripts/results.py")
    info = data(args.results, args.server_package, args.mac_suite)
    info["layout"] = "stacked" if args.mobile else "wide"
    if info["synthetic"] and not args.out.resolve().is_relative_to((ROOT / ".run").resolve()):
        p.error("synthetic previews must stay inside .run/")
    with staging(args.out) as tmp:
        render(info, Path(tmp), stem)
        print(json.dumps(write_outputs(args.out, marker, Path(tmp), info), sort_keys=True))


if __name__ == "__main__":
    main()
