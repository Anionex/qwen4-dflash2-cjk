"""Package completed Mac runs or recompute their comparisons from redacted logs.

No engine startup, tokenizer or held-out prompt files are needed. See mac_release.md.
"""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import tempfile

from bench_report import paired, spread
from common import LOCK, ROOT, atomic_json, read_rows, token_hash
import freeze
from mac_bench import SEALED, sha
from mac_public import PUBLIC_SHA256, SALT
from mac_report import pooled, report


MAIN = ["ar", "mtp", "original", "incoai", "cjk"]
PUBLIC = [*MAIN[:-1], "tc", "onpolicy", "cjk"]
LANGS = ("zh", "ja", "ko", "en", "code")
SOURCES = {"audit": "final-audit", "main": "final", "public": "public"}
FIELDS = ("id", "lang", "scenario", "mode", "trial", "input_sha256", "output_sha256",
          "output", "cycles", "accepted", "proposed", "head_prefill_s", "prefill_s", "decode_s", "e2e_s")
AUDIT = ("retained_rows", "paired_rows", "same_top_two", "min_margin")
METHOD = dict(engine="Splash", target="Qwen4-35B-A3B-Hybrid-Q4-MLX",
              splash="150a5c52b1a89f6ed398ca2079a477daf7ca993f", recipe="c63af32d569bd939d978d2099561d096672ef228",
              tokenizer_revision=LOCK["teacher"]["revision"], context=4096, max_tokens=128, expert_memory="6G",
              ple_memory="32M", concurrency=1, temperature=0, thinking=False, reasoning_effort="off",
              mtp_depth=2, verify_rows="all", kv="int8", state="fp32")
SHARED = ("kernel", "hardware", "os_version", "binary_sha256", "metal_sha256", "target_sha256",
          "target_config_sha256", "tokenizer", "draft_loading", "runner_sha256", "build_sha256",
          "head_sha256", "common_sha256")


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def load(path):
    return json.loads(path.read_bytes())


def sha_format(s):
    return isinstance(s, str) and re.fullmatch("[a-f0-9]{64}", s)


def sanitize(row, reference, audit, benchmark):
    """Only counters and hashes cross the private/public boundary."""
    ids = row["output_ids"]
    check(len(ids) == row["output"] and token_hash(ids) == row["output_sha256"]
          and all(type(t) is int and 0 <= t < 248320 for t in ids)
          and (len(ids) == 128 or ids[-1] in (248044, 248046)), "bad output or digest")
    item = {k: row[k] for k in FIELDS}
    item["prompt_tokens"] = row["prompt"]
    ref_ids = reference["output_ids"]
    item["first_diff_vs_ar"] = (None if ids == ref_ids else
                                next((i for i, (x, y) in enumerate(zip(ids, ref_ids)) if x != y),
                                     min(len(ids), len(ref_ids))))
    if benchmark is not None:
        item["benchmark"] = benchmark
    if audit:
        scores = row["greedy_audit"]
        check(len(scores) in (len(ids)-1, len(ids)) and [s["token"] for s in scores[:len(ids)-1]] == ids[1:]
              and all(s["pos"] == row["prompt"] + i and math.isfinite(s["score"])
                      and math.isfinite(s["runner_score"]) and s["score"] >= s["runner_score"]
                      for i, s in enumerate(scores, 1)), "invalid retained-row audit")
        pairs = same = 0
        if row["mode"] != "ar" and ids[0] == reference["output_ids"][0]:
            n = min(row["output"], reference["output"]) - 1
            for x, y in zip(scores[:n], reference["greedy_audit"][:n], strict=True):
                pairs += 1
                same += x == y
                if x["token"] != y["token"]:
                    break
        item.update(retained_rows=len(scores), paired_rows=pairs, same_top_two=same,
                    min_margin=min((s["score"]-s["runner_score"] for s in scores), default=None))
    else:
        check("greedy_audit" not in row, "audit data in timed run")
    return item


def prepare(src, dest, name):
    """Read the completed ledgers only. A partial mode is never exported."""
    audit = name == "audit"
    plan = load(src/"plan.json")
    rows = list(read_rows(src/"raw.jsonl"))
    check(report(rows, audit) == load(src/"summary.json"), "private summary does not reproduce")
    reference = {(r["trial"], r["id"]): r for r in rows if r["mode"] == "ar"}
    dest.mkdir()
    # Keep only the preregistered configuration. No local paths or token arrays.
    keys = set(METHOD) | set(SHARED) | {"audit", "final", "modes", "repeats", "per_lang", "drafts",
                                      "draft_config_sha256", "draft_revisions", "input_sha256", "prompt_hashes"}
    check(plan.keys() == keys, "unexpected plan fields")
    atomic_json(dest/"plan.json", plan)
    benchmarks = {}
    if name == "public":
        selection = load(src/"selection.json")
        check(selection.keys() == {"supplement", "source_sha256", "per_lang", "salt", "modes",
                                   "selected_sha256", "items", "script_sha256"}
              and all(set(r) == {"id", "lang", "scenario", "benchmark"} for r in selection["items"]),
              "unexpected selection fields")
        benchmarks = {r["id"]: r["benchmark"] for r in selection["items"]}
        atomic_json(dest/"selection.json", selection)
    with (dest/"raw.jsonl").open("x", encoding="utf8") as f:
        for row in rows:
            item = sanitize(row, reference[row["trial"], row["id"]], audit, benchmarks.get(row["id"]))
            print(json.dumps(item, ensure_ascii=False, allow_nan=False), file=f)


def check_plan(name, plan, shared, seal, selection):
    audit, public = name == "audit", name == "public"
    independent = seal.get("panel") == "independent"
    main_quota = 10 if independent else 12
    modes = PUBLIC if public else MAIN
    check(all(plan[k] == v for k, v in METHOD.items()) and all(plan[k] == shared[k] for k in SHARED)
          and plan["final"] == (name == "main") and plan["audit"] == audit and plan["modes"] == modes
          and plan["repeats"] == (1 if audit else 3) and plan["per_lang"] == (main_quota if name == "main" else 0),
          f"{name} plan or shared engine changed")
    kernel = plan["kernel"]
    check(kernel["profile"] == "linear" and kernel["stage_expert_tiles"] is True
          and kernel["decode_kernel_selection_rows"] == 8 and kernel["draft_children"] == 1
          and kernel["lookup"] is False and kernel["binary_sha256"] == plan["binary_sha256"]
          and len(plan["target_sha256"]) == 11 and all(sha_format(h) for h in plan["target_sha256"].values()),
          "unexpected Metal profile or target")
    drafts = plan["drafts"]
    check(set(drafts) == set(plan["draft_config_sha256"]) == set(modes[2:])
          and len(set(drafts.values())) == len(drafts) and drafts["cjk"] == seal["candidate_sha256"]
          and plan["draft_config_sha256"]["cjk"] == seal["config_sha256"]
          and plan["draft_revisions"] == {m: LOCK[m]["revision"] for m in modes[2:-1]}
          and all(drafts[m] == LOCK[m]["files"]["model.safetensors"]["sha256"] for m in modes[2:-1])
          and all(plan["draft_config_sha256"][m] == shared["draft_config_sha256"][m] for m in MAIN[2:]),
          "changed draft, config or candidate seal")
    if public:
        check(selection["supplement"] is True and selection["source_sha256"] == seal["sources"]["public"]["sha256"]
              and (not independent or selection["per_lang"] == 4)
              and selection["salt"] == SALT and selection["modes"] == modes and selection["per_lang"] in (3, 4)
              and selection["selected_sha256"] == plan["input_sha256"], "public selection changed")
        return selection["per_lang"]
    check(plan["input_sha256"] == (sha(ROOT/"scripts/mac_pilot.jsonl") if audit else seal["sources"]["original"]["sha256"]),
          "wrong audit or original source commitment")
    return 1 if audit else main_quota


def check_rows(rows, plan, quota, selection=None):
    expected = set(FIELDS) | {"prompt_tokens", "first_diff_vs_ar"}
    if plan["audit"]:
        expected.update(AUDIT)
    if selection:
        expected.add("benchmark")
    first = [r for r in rows if r["trial"] == 1 and r["mode"] == "ar"]
    ids = [r["id"] for r in first]
    check(len(ids) == len(set(ids)) and Counter(r["lang"] for r in first) == Counter({k: quota for k in LANGS})
          and [r["input_sha256"] for r in first] == plan["prompt_hashes"][1:],
          "wrong prompt counts, strata or input hashes")
    if selection:
        check(selection["items"] == [{k: r[k] for k in ("id", "lang", "scenario", "benchmark")} for r in first],
              "public prompt identity changed")
    order = []
    modes = plan["modes"]
    for trial in range(1, plan["repeats"]+1):
        active = {1: modes, 2: modes[::-1], 3: modes[1:] + modes[:1]}[trial]
        order.extend((trial, mode, ident) for mode in active for ident in (ids[::-1] if trial == 2 else ids))
    check(order == [(r["trial"], r["mode"], r["id"]) for r in rows], "missing, duplicate or reordered request")
    original = {r["id"]: r for r in first}
    references = {(r["trial"], r["id"]): r for r in rows if r["mode"] == "ar"}
    for r in rows:
        check(set(r) == expected and all(r.get(k) == original[r["id"]].get(k)
              for k in ("input_sha256", "prompt_tokens", "lang", "scenario", "benchmark"))
              and sha_format(r["input_sha256"]) and sha_format(r["output_sha256"]), "unpaired or unredacted row")
        n, cycles, good, proposed = (r[k] for k in ("output", "cycles", "accepted", "proposed"))
        ref = references[r["trial"], r["id"]]
        diff = r["first_diff_vs_ar"]
        if ref["output_sha256"] == r["output_sha256"]:
            check(diff is None and n == ref["output"], "inconsistent matching output")
        else:
            check(type(diff) is int and 0 <= diff <= min(n, ref["output"])
                  and (diff < n or n != ref["output"]), "invalid first difference")
        depth = {"ar": 0, "mtp": 2}.get(r["mode"], 7)
        check(all(type(x) is int and x >= 0 for x in (n, cycles, good, proposed, r["prompt_tokens"]))
              and 1 <= n <= 128 and 0 < r["prompt_tokens"] <= 4096-128 and good <= proposed <= depth*cycles
              and n - good - cycles in (0, 1) and (n == 1) == (cycles == 0)
              and (cycles == n-1 if depth == 0 else n <= 2 or proposed > 0)
              and (n == 1 or (r["head_prefill_s"] > 0) == (r["mode"] == "mtp")),
              "invalid proposal, mode or token accounting")
        check(all(math.isfinite(r[k]) and r[k] >= 0 for k in ("e2e_s", "decode_s", "prefill_s", "head_prefill_s"))
              and r["e2e_s"] > 0 and r["e2e_s"] + .0000011 >= r["prefill_s"] + r["decode_s"]
              and r["head_prefill_s"] <= r["prefill_s"] + .0000011, "invalid request times")
        if plan["audit"]:
            check(r["retained_rows"] in (n-1, n) and 0 <= r["same_top_two"] <= r["paired_rows"] <= n-1
                  and (r["min_margin"] >= 0 if r["retained_rows"] else r["min_margin"] is None),
                  "invalid greedy audit counts")


def measures(rows, reference):
    trials = defaultdict(list)
    for r in rows:
        trials[r["trial"]].append(r)
    runs = [pooled(rr) for rr in trials.values()]
    result = pooled(rows)
    verified = [r for r in rows if r["cycles"] and r["mode"] != "ar"]
    cycles = sum(r["cycles"] for r in verified)
    n = sum(r["output"] for r in verified)
    hashes = {(r["id"], r["trial"]): r["output_sha256"] for r in rows}
    result.update(trials=runs, verified_al=n/cycles if cycles else None,
                  decode_only_al=(n-len(verified))/cycles if cycles else None,
                  prefill_only=sum(r["cycles"] == 0 for r in rows),
                  output_differences_vs_ar=sum(h != reference[k] for k, h in hashes.items()),
                  differences_vs_first_trial=sum(h != hashes[i, 1] for (i, _), h in hashes.items()))
    for key in ("e2e_tps", "al", "decode_tps"):
        values = [run[key] for run in runs if run[key] is not None]
        result[key+"_spread"] = spread(values) if values else None
    return result


def comparisons(rows, modes, draws):
    """Reuse the cloud paired bootstrap. Only the output length enters paired()."""
    reference = {(r["id"], r["trial"]): r["output_sha256"] for r in rows if r["mode"] == "ar"}
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        lang, scene = row["lang"], row["scenario"]
        names = ["all", "lang/"+lang, "scenario/"+scene, lang+"/"+scene]
        if lang in ("zh", "ja", "ko"):
            names.append("cjk")
        if "benchmark" in row:
            names.extend(["benchmark/"+row["benchmark"], lang+"/benchmark/"+row["benchmark"]])
        for group in names:
            groups[group][row["mode"]].append(row)
    results = {}
    for group, values in sorted(groups.items()):
        metrics = {m: measures(values[m], reference) for m in modes}
        # range is a length-only view, never serialized as token IDs.
        data = {m: {(r["id"], r["trial"]): dict(elapsed_ns=round(r["e2e_s"]*1e9),
                   output_ids=range(r["output"]), audit={"verify": r["cycles"] if m != "ar" else 0})
                    for r in values[m]} for m in modes}
        versus = {}
        for mode in modes[:-1]:
            pair = paired(sorted(data["cjk"]), data["cjk"], data[mode], draws)
            own, other = metrics["cjk"]["al"], metrics[mode]["al"]
            pair["verified_al_delta_pct"] = pair.pop("al_delta_pct")
            pair["verified_al_ratio_ci95"] = pair.pop("al_ratio_ci95")
            pair["mac_al_delta_pct"] = 100*(own/other-1) if own and other else None
            versus[mode] = pair
        results[group] = dict(metrics=metrics, candidate_vs=versus)
    return results


def recompute(root, suites, draws):
    seal = load(root/freeze.SEAL)
    freeze.check_seal(seal)
    check((root/freeze.SEAL).read_bytes() == freeze.canonical(seal), "noncanonical candidate lock")
    check(suites in (["audit", "main"], list(SOURCES)) and 0 <= draws <= 100000,
          "unexpected suite selection or bootstrap count")
    shared = load(root/"main/plan.json")
    pinned = load(ROOT/"evidence/mac-preflight/linear/public-draft-audit/plan.json")
    check(all(shared[k] == pinned[k] for k in ("target_sha256", "target_config_sha256", "tokenizer")),
          "different Hybrid Q4 or tokenizer")
    results = dict(suites=suites, bootstrap_draws=draws, candidate_sha256=seal["candidate_sha256"],
                   frozen_at=seal["frozen_at"], public_supplement="public" in suites,
                   bootstrap="Paired prompts, all three trials kept together. Seed 20261209.",
                   al="Mac pooled output / cycles. verified_al excludes requests without a verification. "
                      "decode_only_al also excludes each first token. AR has no AL.",
                   timing="Cold request begin through end, including prefill. Excludes model startup, "
                          "warmup, tokenizer, external MTP reset and file I/O.")
    if seal.get("panel") == "independent":
        results.update(panel=seal["panel"], panel_sha256=seal["panel_sha256"])
    for name in suites:
        folder = root/name
        plan = load(folder/"plan.json")
        check(plan["prompt_hashes"][0] == pinned["prompt_hashes"][0]
              and all(plan["draft_config_sha256"][m] == pinned["draft_config_sha256"][m]
                  for m in plan["modes"][2:-1]), "changed public draft config")
        selection = load(folder/"selection.json") if name == "public" else None
        quota = check_plan(name, plan, shared, seal, selection)
        rows = list(read_rows(folder/"raw.jsonl"))
        check_rows(rows, plan, quota, selection)
        if name == "audit":
            ref = {r["id"]: r["output_sha256"] for r in rows if r["mode"] == "ar"}
            results["audit"] = dict(calls=len(rows), emitted_decode_tokens=sum(r["output"]-1 for r in rows),
                                    retained_rows=sum(r["retained_rows"] for r in rows),
                                    equal_prefix_score_pairs=sum(r["paired_rows"] for r in rows),
                                    matching_exported_top_two=sum(r["same_top_two"] for r in rows),
                                    output_differences_vs_ar=sum(r["output_sha256"] != ref[r["id"]] for r in rows))
        else:
            results[name] = dict(calls=len(rows), prompts=quota*5, per_lang=quota,
                                 groups=comparisons(rows, plan["modes"], draws))
    return results


def markdown(result):
    def fmt(value, pattern=".2f"):
        return format(value, pattern) if value is not None else "—"
    audit = result["audit"]
    lines = ["# Mac Hybrid Q4 复测", "", f"候选 SHA-256 为 `{result['candidate_sha256']}`。",
             "单并发贪心，4096 上下文，最多生成 128 个 token。各草稿由 Splash 加载时重新量化投影。",
             "端到端速度按总输出除以引擎请求总秒数计算，含预填充。± 后为三轮吞吐的样本标准差。",
             "AL 沿用 Mac 协议的总输出除以解码循环数。AR 不适用。各组独立统计。",
             "预热、模型加载和单独的正确性检查不计时。公开题仅用于测量解码性能。", "",
             f"独立审计共 {audit['calls']} 次请求、{audit['retained_rows']} 个保留行。"
             f"与 AR 相同前缀下前两名及导出分数一致 {audit['matching_exported_top_two']}"
             f" / {audit['equal_prefix_score_pairs']}，完整输出不同 {audit['output_differences_vs_ar']} 次。"]
    for name, title in (("main", "分层主组"), ("public", "公开基准补充组")):
        if name not in result:
            lines += ["", "本包未包含公开基准补充组。"]
            continue
        study = result[name]
        groups = study["groups"]
        lines += ["", f"## {title}", "", f"{study['prompts']} 题，每种语言 {study['per_lang']} 题，"
                  f"各模式三轮，共 {study['calls']} 次计时请求。", "",
                  "| 分组 | 模式 | 端到端 tok/s ± SD | 解码 tok/s | AL | 对 AR 输出差异 / 请求 | 跨轮差异 |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
        for key in ["all", "cjk", *["lang/"+lang for lang in LANGS]]:
            for mode, m in groups[key]["metrics"].items():
                lines.append(f"| {key} | {mode} | {m['e2e_tps']:.2f} ± {fmt(m['e2e_tps_spread']['sd'])} | "
                             f"{fmt(m['decode_tps'])} | {fmt(m['al'], '.3f')} | "
                             f"{m['output_differences_vs_ar']} / {m['calls']} | {m['differences_vs_first_trial']} |")
        lines += ["", "### CJK 相对各基线的变化", "",
                  "正值表示吞吐或 AL 增加。区间按题目配对重采样，保留同题三轮，未作多重比较校正。"
                  "原始计数、各轮波动及按场景拆分见同目录的 comparisons.json。", "",
                  "| 分组 | 基线 | 吞吐变化 | 吞吐比 95% 区间 | AL 变化 |",
                  "| --- | --- | ---: | ---: | ---: |"]
        for key in ["all", "cjk", *["lang/"+lang for lang in LANGS]]:
            for mode, pair in groups[key]["candidate_vs"].items():
                ci = pair["speedup_ci95"]
                bounds = f"{ci[0]:.3f}–{ci[1]:.3f}" if ci else "—"
                delta = pair["mac_al_delta_pct"]
                al = f"{delta:+.2f}%" if delta is not None else "—"
                lines.append(f"| {key} | {mode} | {pair['speed_delta_pct']:+.2f}% | {bounds} | {al} |")
    return "\n".join(lines) + "\n"


def digests(root, suites):
    expected = {freeze.SEAL, "comparisons.json", "results.md"}
    expected.update(f"{name}/{file}" for name in suites for file in ("plan.json", "raw.jsonl"))
    if "public" in suites:
        expected.add("public/selection.json")
    entries = list(root.rglob("*"))
    check(not any(p.is_symlink() for p in entries)
          and {str(p.relative_to(root)) for p in entries if p.is_dir()} == set(suites)
          and {str(p.relative_to(root)) for p in entries if not p.is_dir()} - {"sha256.json"} == expected,
          "unexpected or linked release files")
    hashes = {}
    for key in sorted(expected):
        body = (root/key).read_text()
        check(not any(word in body for word in ('"/Users/', '"/private/', '"prompt":', '"input_ids":',
                  '"output_ids":', '"greedy_audit":', '"token":', '"runner":')), "unredacted field or local path")
        hashes[key] = sha(root/key)
    return hashes


def verify(root):
    previous = load(root/"comparisons.json")
    suites = previous["suites"]
    check(suites in (["audit", "main"], list(SOURCES)), "unsupported package layout")
    check(not (root/"sha256.json").is_symlink() and digests(root, suites) == load(root/"sha256.json"),
          "evidence hashes changed")
    result = recompute(root, suites, previous["bootstrap_draws"])
    check(result == previous and markdown(result) == (root/"results.md").read_text(), "summary does not reproduce")
    return result


def package(root, out, candidate, main_only=False, draws=2000):
    seal = freeze.read_seal(candidate)
    suites = ["audit", "main"] if main_only else list(SOURCES)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as work:
        stage = Path(work)/"package"
        stage.mkdir()
        (stage/freeze.SEAL).write_bytes(freeze.canonical(seal))
        for name in suites:
            prepare(root/SOURCES[name], stage/name, name)
        result = recompute(stage, suites, draws)
        atomic_json(stage/"comparisons.json", result)
        (stage/"results.md").write_text(markdown(result), encoding="utf-8")
        atomic_json(stage/"sha256.json", digests(stage, suites))
        verify(stage)
        stage.rename(out)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="action", required=True)
    pack = commands.add_parser("pack", help="Export to a new directory and verify before installing it")
    pack.add_argument("--root", type=Path, required=True, help="Contains final-audit/, final/ and public/")
    pack.add_argument("--candidate", type=Path, required=True, help="Frozen directory including candidate.lock.json")
    pack.add_argument("--out", type=Path, required=True)
    pack.add_argument("--main-only", action="store_true", help="Declare the missing public supplement explicitly")
    pack.add_argument("--draws", type=int, default=2000)
    audit = commands.add_parser("verify", help="Recompute the public package without any model or prompt files")
    audit.add_argument("--root", type=Path, required=True)
    a = p.parse_args()
    if a.action == "pack":
        result = package(a.root, a.out, a.candidate, a.main_only, a.draws)
    else:
        result = verify(a.root)
    print(json.dumps(dict(verified=True, candidate_sha256=result["candidate_sha256"],
                          calls={name: result[name]["calls"] for name in result["suites"]})))


if __name__ == "__main__":
    main()
