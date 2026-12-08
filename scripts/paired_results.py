"""Show per-baseline throughput and AL intervals for verified public evidence.

Use the same --server, --mac and --out directories as results.py. Input packages
retain their own recorded bootstrap draw counts. Never pool studies or devices.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import random

import bench
from common import atomic_json, read_rows
from mac_release import LANGS
import results


SEED = 20261209


def check_trials(rows):
    """bench_report already pairs modes. Also require a complete prompt × trial grid."""
    prompts, seen = {}, defaultdict(set)
    for row in rows:
        if row["role"] != "measure":
            continue
        key, trial = row["id"], row["trial"]
        signature = tuple(row.get(k) for k in ("prompt_sha256", "input_tokens", "lang", "scenario",
                                               "suite", "benchmark"))
        if prompts.setdefault(key, signature) != signature or trial in seen[key]:
            raise ValueError("duplicate trial or changed prompt between trials")
        seen[key].add(trial)
    if not seen or any(t != set(range(len(t))) or t != next(iter(seen.values())) for t in seen.values()):
        raise ValueError("incomplete measurement trials")


def mac_groups(rows):
    """Only the published aggregate, language and benchmark groups need an AL interval."""
    groups = defaultdict(list)
    for row in rows:
        lang = row["lang"]
        groups["all"].append(row)
        groups["lang/" + lang].append(row)
        if lang in ("zh", "ja", "ko"):
            groups["cjk"].append(row)
        if "benchmark" in row:
            name = "benchmark/" + row["benchmark"]
            groups[name].append(row)
            groups[lang + "/" + name].append(row)
    return groups


def mac_al_interval(rows, baseline, draws, pair):
    """Match mac_report.pooled, including prefill-only outputs in its numerator."""
    if pair["mac_al_delta_pct"] is None or not draws:
        return None
    subset = [r for r in rows if r["mode"] in ("cjk", baseline)]
    if all(r["cycles"] and r["proposed"] for r in subset):
        return pair["verified_al_ratio_ci95"]
    # bench_report.paired excludes zero-verification requests. Only in the edge
    # case above do we need to replay its prompt draws with Mac's numerator.
    clusters = defaultdict(lambda: [0] * 6)
    for r in subset:
        offset = 0 if r["mode"] == "cjk" else 3
        for j, field in enumerate(("output", "cycles", "proposed")):
            clusters[r["id"]][offset+j] += r[field]
    if len(clusters) < 2:
        return None
    # mac_release.comparisons sorts the paired (id, trial) keys before sampling.
    pairs = [clusters[k] for k in sorted(clusters)]
    rng, ratios = random.Random(SEED), []
    for _ in range(draws):
        a, v, p, b, w, q = map(sum, zip(*rng.choices(pairs, k=len(pairs))))
        if v and w and p and q:
            ratios.append(a*w/(b*v))
    ratios.sort()
    return [ratios[int((len(ratios)-1)*q)] for q in (.025, .975)] if ratios else None


def supplement(root, study):
    """Restore the paired intervals omitted by results.tables after a verified replay."""
    is_mac = study["platform"] == "mac"
    if is_mac:
        suite = study["suite"]
        original = bench.load(root/"comparisons.json")[suite]["groups"]
        rows = mac_groups(read_rows(root/suite/"raw.jsonl"))
        keys = ["all", "cjk", *("lang/" + l for l in LANGS)]
        keys += sorted(set(rows) - set(keys))
    else:
        phase = study["phase"]
        original = bench.load(root/f"report-{phase}.json")["groups"]
        check_trials(read_rows(root/study["baseline"]/phase/"raw.jsonl"))
        keys = ["all", "cjk", *LANGS, "public", "cjk/public", *(l + "/public" for l in LANGS)]
        keys += sorted(k for k in original if k.startswith("benchmark:") or "/benchmark:" in k)
    groups = {}
    for key in keys:
        if key not in study["groups"]:
            continue
        group = study["groups"][key]
        # Preserve results.py's suppression of comparisons across different settings.
        for mode, pair in group["candidate_vs"].items():
            raw = original[key]["candidate_vs"][mode]
            pair["al_ratio_ci95"] = (mac_al_interval(rows[key], mode, study["draws"], raw)
                                     if is_mac else raw["al_ratio_ci95"])
            pair["latency_speedup_ci95"] = raw["latency_speedup_ci95"]
        groups[key] = group
    return dict(study, groups=groups)


def change(pair, metric):
    if not pair or pair[metric + "_delta_pct"] is None:
        return "—"
    delta = results.pct(pair[metric + "_delta_pct"])
    ci = pair["speedup_ci95" if metric == "speed" else "al_ratio_ci95"]
    if ci is None:
        return delta
    lo, hi = (results.pct(100 * (x - 1)) for x in ci)
    return f"{delta} [{lo}, {hi}]"


def markdown(studies):
    lines = ["# 各设备与对照模型的配对结果", "",
             "每行先列该模式的实测值，再列候选相对该模式的变化。正值表示候选更高。"
             "吞吐为总输出 token 数除以总端到端秒数。± 表示逐轮指标的样本标准差，单轮省略。",
             "服务器 AL 用执行过验证的请求总输出除以总验证次数。Mac AL 用全部输出除以总解码循环数。"
             "无草稿 AR 的 AL 留空。公开题用于测量解码性能。",
             f"方括号为 95% 配对百分位区间。以题为单位有放回抽样，保留同题全部轮次，种子 {SEED}。"
             "仅一题或指标无定义时省略区间。多组比较未经多重校正，设备、套件及采样阶段分别统计。", ""]
    for s in studies:
        device = "Mac" if s["platform"] == "mac" else "服务器"
        lines += [f"## {device} · {results.esc(s['package'])} · {s.get('suite', s['split'])} · {s['phase']}", "",
                  f"设备为 {results.esc(s['hardware'])}，候选为 `{results.esc(s['candidate'])}`，"
                  f"重采样 {s['draws']} 次。[复算来源]({s['report']['href']})", ""]
        if s["settings_differences"]:
            lines += ["**运行设置有差异，仅展示各模式实测值。**", ""]
        lines += ["| 分组 | 模式 | 题 × 轮 | 端到端 tok/s | AL | 候选吞吐变化 | 候选 AL 变化 |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
        for label, group in s["groups"].items():
            for mode, m in group["metrics"].items():
                pair = group["candidate_vs"].get(mode)
                lines.append(f"| {results.esc(label)} | {results.esc(mode)} | {m['prompts']} × {m['trials']} | "
                             f"{results.metric(m['tokens_s'], m['tokens_s_sd'], 2)} | "
                             f"{results.metric(m['al'], m['al_sd'], 3)} | "
                             f"{change(pair, 'speed')} | {change(pair, 'al')} |")
        lines.append("")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server", type=Path, action="append", default=[], help="bench_report.py --public-out")
    p.add_argument("--mac", type=Path, help="mac_release.py pack directory")
    p.add_argument("--permutations", type=int, help="Pass through a distribution-only permutation count")
    p.add_argument("--out", type=Path, required=True, help="Write paired_results.md and paired_results.json")
    a = p.parse_args(argv)
    roots = [*a.server, *([a.mac] if a.mac else [])]
    if not roots or (a.permutations is not None and a.permutations < 1):
        p.error("supply a public bundle and a positive permutation count")
    if any(a.out.resolve().is_relative_to(r.resolve()) for r in roots):
        p.error("keep the supplement outside evidence bundles")
    studies = [supplement(root, s) for root in a.server
               for s in results.server_studies(root, a.out, a.permutations) if s["phase"] != "distribution"]
    if a.mac:
        studies.extend(supplement(a.mac, s) for s in results.mac_studies(a.mac, a.out))
    if not studies:
        p.error("no timed phases in the supplied evidence")
    text = markdown(studies)
    a.out.mkdir(parents=True, exist_ok=True)
    atomic_json(a.out/"paired_results.json", dict(schema="qwen4-dflash2-cjk/paired-v1", seed=SEED, studies=studies))
    (a.out/"paired_results.md").write_text(text, encoding="utf-8")
    print(f"Verified {len(studies)} timed sections in {a.out}")


if __name__ == "__main__":
    main()
