"""Recheck public benchmark bundles and render each independent study in Chinese."""
import argparse
import html
import os
from pathlib import Path
import re
from urllib.parse import quote

import bench
import bench_report as server
import mac_release as mac
from common import LOCK, atomic_json, read_rows
from train_groups import bucket


def evidence(path, out):
    return dict(href=quote(os.path.relpath(path, out)), sha256=bench.sha(path))


def delta(a, b):
    return 100 * (a / b - 1) if a is not None and b else None


def tables(groups, baseline, is_mac, comparable):
    """Use the two protocols' own pooled AL and sample SD, including undefined values."""
    output = {}
    for label, group in groups.items():
        metrics, pairs = {}, {}
        for mode, m in group["metrics"].items():
            n = len(m["trials"])
            speed = m["e2e_tps_spread" if is_mac else "repeated_tokens_s"]
            al = m["al_spread" if is_mac else "repeated_al"]
            metrics[mode] = dict(
                prompts=m["calls"] // n if is_mac else m["prompts"],
                requests=m["calls" if is_mac else "requests"], trials=n,
                outputs=m["output" if is_mac else "outputs"], seconds=m["e2e_s" if is_mac else "seconds"],
                tokens_s=m["e2e_tps" if is_mac else "tokens_s"], tokens_s_sd=speed["sd"],
                al=m["al"], al_sd=al["sd"] if al else None)
        if comparable:
            inco = next((m for name, m in metrics.items() if name.lower() == "incoai"), {})
            for m in metrics.values():
                m.update(speed_vs_ar_pct=delta(m["tokens_s"], metrics[baseline]["tokens_s"]),
                         speed_vs_incoai_pct=delta(m["tokens_s"], inco.get("tokens_s")),
                         al_vs_incoai_pct=delta(m["al"], inco.get("al")))
            for mode, pair in group["candidate_vs"].items():
                pairs[mode] = dict(speed_delta_pct=pair["speed_delta_pct"],
                                   speedup_ci95=pair["speedup_ci95"],
                                   latency_delta_pct=pair["latency_delta_pct"],
                                   al_delta_pct=pair["mac_al_delta_pct" if is_mac else "al_delta_pct"])
        output[label] = dict(metrics=metrics, candidate_vs=pairs)
    return output


def server_studies(root, out, permutations=None):
    reports = {phase: bench.load(root/f"report-{phase}.json") for phase in bench.PHASES
               if (root/f"report-{phase}.json").is_file()}
    if not reports:
        raise ValueError(f"no public reports in {root}")
    # Distribution reports omit the permutation count. A --phase all export
    # uses the same --iterations as the timed phases.
    default_draws = next((r["bootstrap_draws"] for r in reports.values() if "bootstrap_draws" in r), 2000)
    for phase, report in reports.items():
        meta = report["metadata"]
        modes, ar, focus = list(meta), report["baseline"], report["candidate"]
        base = meta[ar]
        if base["width"] or base.get("algorithm", "AR") != "AR":
            raise ValueError("the reference must be autoregressive without a draft")
        for mode in modes:
            if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", mode)
                    or "redaction" not in bench.load(root/mode/phase/"complete.json")):
                raise ValueError("expected bench_report.py --public-out ledgers")
            alias = mode.lower()
            if alias in LOCK and alias != "teacher" and meta[mode].get("draft_sha256") != bench.locked_draft(alias)[1]:
                raise ValueError(f"draft differs from the public lock for {mode}")
        draws = report.get("bootstrap_draws", permutations or default_draws)
        if server.compare(root, modes, phase, ar, focus, draws) != report:
            raise ValueError(f"{phase} summary does not reproduce under {draws} draws")
        differences = {m: list(keys) for m, keys in report["settings_differences"].items()}
        for mode, header in meta.items():
            for key in ("prewarm", "seed_policy"):
                if header.get(key) != base.get(key):
                    differences.setdefault(mode, []).append(key)
        rows = [r for r in read_rows(root/ar/phase/"raw.jsonl") if r["role"] == "measure"]
        params = rows[0]["params"]
        if any(r["params"] != params for r in rows) or params != bench.params(
                phase, params["max_new_tokens"], report["stopping"] == "natural_eos_or_cap"):
            raise ValueError("sampling parameters disagree with the phase or stop policy")
        lengths = [r["input_tokens"] + len(r["output_ids"]) for r in rows]
        study = dict(platform="server", package=root.name, phase=phase, split=report["split"],
                     baseline=ar, candidate=focus, modes=modes, draws=draws, settings_differences=differences,
                     hardware=base["hardware"].get("gpu"), target=base["target"],
                     ar_settings={k: base["resolved"].get(k) for k in (
                         "moe_runner_backend", "kv_cache_dtype", "max_running_requests",
                         "enable_deterministic_inference", "disable_overlap_schedule", "json_model_override_args")},
                     candidate_sha256=meta[focus].get("draft_sha256"),
                     context_limit=base["resolved"]["context_length"], ar_total_tokens=[min(lengths), max(lengths)],
                     params=params, stopping=report["stopping"], schedule_sha256=base["schedule_sha256"],
                     report=evidence(root/f"report-{phase}.json", out),
                     raw={m: evidence(root/m/phase/"raw.jsonl", out) for m in modes})
        if phase == "distribution":
            study.update(tests=len(report["tests"]), flagged=report["flagged"] if not differences else None,
                         uninformative=sum(t["uninformative"] for t in report["tests"]))
        else:
            study["groups"] = tables(report["groups"], ar, False, not differences)
            if phase == "greedy":
                study["prompts_with_output_changes"] = {
                    m: v["prompts_with_output_changes"] for m, v in report["groups"]["all"]["metrics"].items()}
                if not differences:
                    study["differences_vs_ar"] = {m: v["total"] - v["identical"]
                                                   for m, v in report["greedy_parity"].items()}
        yield study


def mac_studies(root, out):
    report = mac.verify(root)
    for name in report["suites"]:
        if name == "audit":
            continue
        plan = mac.load(root/name/"plan.json")
        rows = [r for r in read_rows(root/name/"raw.jsonl") if r["mode"] == "ar"]
        lengths = [r["prompt_tokens"] + r["output"] for r in rows]
        groups = tables(report[name]["groups"], "ar", True, True)
        # check_rows verifies every prompt + cap fits this run's 4096 limit.
        context, = {bucket(n) for n in lengths}
        groups["context:" + context] = groups["all"]
        overall = report[name]["groups"]["all"]["metrics"]
        yield dict(platform="mac", package=root.name, suite=name, phase="greedy", split="test",
                   baseline="ar", candidate="cjk", modes=plan["modes"], draws=report["bootstrap_draws"],
                   settings_differences={}, hardware=plan["hardware"], target=plan["target"],
                   candidate_sha256=report["candidate_sha256"], context_limit=plan["context"],
                   ar_total_tokens=[min(lengths), max(lengths)], input_sha256=plan["input_sha256"],
                   params=dict(temperature=plan["temperature"], max_new_tokens=plan["max_tokens"]),
                   stopping="natural_eos_or_cap", report=evidence(root/"comparisons.json", out),
                   raw={name: evidence(root/name/"raw.jsonl", out)}, groups=groups,
                   differences_vs_ar={m: v["output_differences_vs_ar"] for m, v in overall.items() if m != "ar"},
                   differences_vs_first_trial={m: v["differences_vs_first_trial"] for m, v in overall.items()})


def esc(value):
    return html.escape(str(value)).replace("|", "&#124;").replace("\n", " ").replace("`", "&#96;")


def pct(value):
    return f"{value:+.2f}%" if value is not None else "—"


def metric(value, sd, digits):
    if value is None:
        return "—"
    return f"{value:.{digits}f}" + (f" ± {sd:.{digits}f}" if sd is not None else "")


def render(study):
    s = study
    is_mac, phase = s["platform"] == "mac", s["phase"]
    platform = "Mac · Splash" if is_mac else "服务器 · SGLang"
    title = {"greedy": "贪心", "sample": "随机采样", "distribution": "双 token 分布检查"}[phase]
    scope = {"main": "分层主组", "public": "公开补充组"}.get(s.get("suite"), s["split"])
    lo, hi = s["ar_total_tokens"]
    p = s["params"]
    sampling = f"T={p['temperature']}" + (f"，p={p['top_p']}，k={p['top_k']}" if not is_mac else "")
    stop = "自然 EOS 或上限" if s["stopping"] == "natural_eos_or_cap" else "固定长度"
    links = " · ".join(f"[{esc(m)}]({v['href']})" for m, v in s["raw"].items())
    yield f"## {platform} · {title} · {esc(s['package'])} · {esc(scope)}\n"
    target = LOCK["teacher"]["repo"] if s["target"] == LOCK["teacher"]["revision"] else s["target"]
    yield f"AR 所用设备为 {esc(s['hardware'])}，主模型为 `{esc(target)}`。"
    if not is_mac:
        cfg = s["ar_settings"]
        yield (f"AR 的 MoE 配置为 `{esc(cfg['moe_runner_backend'])}`，KV 为 `{esc(cfg['kv_cache_dtype'])}`，"
               f"并发上限为 {cfg['max_running_requests']}。")
    yield f"本次配置的上下文上限为 {s['context_limit']}，AR 受测总长度范围为 {lo}–{hi} token。"
    yield f"{sampling}，{stop}，输出上限 {p['max_new_tokens']} token。"
    yield f"报告指定的比较对象为 `{esc(s['candidate'])}`，权重摘要 `{(s['candidate_sha256'] or '—')[:12]}`。\n"
    yield f"[复算报告]({s['report']['href']}) · 原始记录 {links}\n"
    comparable = not s["settings_differences"]
    if not comparable:
        yield "**各模式的运行设置有差异。本节仅列各自的测量值，不计算模式间变化。**\n"
        for m, keys in s["settings_differences"].items():
            yield f"- `{m}` 与 `{s['baseline']}` 不同的字段为 " + "、".join(f"`{esc(k)}`" for k in keys)
        yield ""
    if phase == "distribution":
        if comparable:
            yield f"共 {s['tests']} 项置换检验，Holm 校正后 {s['flagged']} 项触发警报，{s['uninformative']} 项仅出现一种结果。"
            yield "未触发警报也可能漏掉较小的分布差异。\n"
        else:
            yield f"原报告包含 {s['tests']} 项检验，其中 {s['uninformative']} 项仅出现一种结果。\n"
        return
    groups = s["groups"]
    if phase == "greedy":
        varying = "differences_vs_first_trial" if is_mac else "prompts_with_output_changes"
        if groups["all"]["metrics"][s["baseline"]]["trials"] > 1:
            label = "与首轮输出不同的后续请求数" if is_mac else "跨轮输出出现变化的题数"
            yield label + "为 " + "，".join(f"{m} {v}" for m, v in s[varying].items()) + "。\n"
        if comparable:
            yield "与 AR 完整输出不同的请求数为 " + "，".join(
                f"{m} {v}" for m, v in s["differences_vs_ar"].items()) + "。\n"
    primary = ["all", "cjk", *[("lang/" if is_mac else "") + lang for lang in mac.LANGS]]
    detail = [k for k in groups if k in ("private", "public") or k.startswith(
        ("suite:", "context:", "benchmark:", "scenario:", "scenario/", "benchmark/"))]
    for expanded, labels in ((True, primary), (False, sorted(detail))):
        if not expanded:
            yield "<details><summary>按场景、长度和题组展开</summary>\n"
        header = "| 分组 | 模式 | 题 / 请求 / 轮 | 端到端 tok/s | AL |"
        rule = "| --- | --- | ---: | ---: | ---: |"
        if comparable:
            header += " 速度对 AR | 速度对 IncoAI | AL 对 IncoAI |"
            rule += " ---: | ---: | ---: |"
        yield header
        yield rule
        for key in labels:
            if key not in groups:
                continue
            for mode, m in groups[key]["metrics"].items():
                row = (f"| {esc(key)} | {esc(mode)} | {m['prompts']} / {m['requests']} / {m['trials']} | "
                       f"{metric(m['tokens_s'], m['tokens_s_sd'], 2)} | {metric(m['al'], m['al_sd'], 3)} |")
                if comparable:
                    row += f" {pct(m['speed_vs_ar_pct'])} | {pct(m['speed_vs_incoai_pct'])} | {pct(m['al_vs_incoai_pct'])} |"
                yield row
        yield ""
        if not expanded:
            yield "</details>\n"
    if comparable:
        yield f"### `{s['candidate']}` 在本组全部题目上相对各模式的变化\n"
        yield "| 对照模式 | 速度变化 | 吞吐比 95% 区间 | 时延变化 | AL 变化 |"
        yield "| --- | ---: | ---: | ---: | ---: |"
        for mode, pair in groups["all"]["candidate_vs"].items():
            ci = pair["speedup_ci95"]
            interval = f"{ci[0]:.3f}–{ci[1]:.3f}" if ci else "—"
            yield (f"| {mode} | {pct(pair['speed_delta_pct'])} | {interval} | "
                   f"{pct(pair['latency_delta_pct'])} | {pct(pair['al_delta_pct'])} |")
        yield ""


def markdown(result):
    lines = ["# Qwen4 DFlash2 CJK 解码实测", "",
             "各节独立统计。公开基准采用自定义提示，只测解码性能。分组有重叠，长度按同题同轮 AR 的实际输入加输出划分。",
             "端到端速度为总输出 token 数除以请求总秒数，含预填充。服务器从调用 Engine.generate 到返回计时，Mac 从冷请求开始到结束计时。",
             "服务器 AL 只统计至少验证一次的请求，取其总输出除以总验证次数。Mac AL 为总输出除以解码循环总数。无草稿 AR 无 AL。",
             "IncoAI 指未微调的公开草稿。分组 cjk 包含 zh、ja、ko，Mac 的模式 cjk 指本次冻结的候选。",
             "± 后为各轮的样本标准差，单轮省略。变化率为本模式与对照之比减一，时延降低用负值表示。— 表示不适用或无该对照。",
             "吞吐比区间按题目配对重采样，保留同题全部轮次，未做多重比较校正。完整分组及证据摘要见 [results.json](results.json)。", ""]
    for study in result["studies"]:
        lines.extend(render(study))
    return "\n".join(lines).rstrip() + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server", type=Path, action="append", default=[], help="Repeat for independent public bundles")
    p.add_argument("--mac", type=Path, help="Directory produced by mac_release.py pack")
    p.add_argument("--permutations", type=int, help="Distribution-only --iterations, defaults to a timed report or 2000")
    p.add_argument("--out", type=Path, required=True, help="Directory for results.md and results.json")
    a = p.parse_args(argv)
    if not (a.server or a.mac) or (a.permutations is not None and a.permutations < 1):
        p.error("supply a public bundle and a positive permutation count")
    if any(a.out.resolve().is_relative_to(root.resolve()) for root in [*a.server, *([a.mac] if a.mac else [])]):
        p.error("keep rendered files outside evidence bundles")
    studies = [s for root in a.server for s in server_studies(root, a.out, a.permutations)]
    if a.mac:
        studies.extend(mac_studies(a.mac, a.out))
    result = dict(schema="qwen4-dflash2-cjk/results-v1", studies=studies)
    text = markdown(result)
    a.out.mkdir(parents=True, exist_ok=True)
    atomic_json(a.out/"results.json", result)
    (a.out/"results.md").write_text(text, encoding="utf-8")
    print(f"Verified {len(studies)} sections in {a.out}")


if __name__ == "__main__":
    main()
