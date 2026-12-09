"""Reproduce the Chinese validation screen of measured linear, overlapping DFlash2 engines."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

import bench
import cover_qsa
from common import ROOT, atomic_json, read_rows
from continuation_audit import nonsealed
from dynamic_audit import audit_request
from select_online import PROMPTS
from variant_report import checked, compare, require


MODE = "MixEarly"
PRESET = "variant-MixEarly.json"
COMPARISON = "vs-plain-MixEarly.json"
WEIGHTS = "10e4fecdb3b8355d669fb64d0191fdde8ea1404f5ece6c6aae30ce24ba010c44"
SCHEDULE = "dd991c57e2a81ae084a7abd5e0919e7396b403e441479a161e570cd8359db14b"
PAIR_FIELDS = ("seq", "role", "id", "trial", "lang", "scenario", "suite", "benchmark",
               "input_tokens", "prompt_sha256", "params")


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def excluded(plan):
    require(plan["split"] == "validation" and plan["prompts_sha256"] == PROMPTS
            and plan["mode"] == MODE, "unexpected preset identity")
    if "strategy" in plan:
        require(str(plan["strategy"]).startswith("tree") and "policy" in plan, "unknown strategy")
        return "tree verifier"
    if plan["branch"] is not None:
        return "alternative proposal policy"
    if plan["synchronous"]:
        return "synchronous scheduler"
    if not plan["patches"]:
        return "no engine patch"
    if (plan["prompts"], plan["repeats"]) != (29, 3):
        return "outside the 29-prompt three-repeat screen"
    return None


def measured_grid(rows):
    require(len(rows) == 93, "expected 87 measurements and six warmup or boundary records")
    ids = [r["meta"]["id"] for r in rows]
    require(len(set(ids)) == 93, "reused request ID")
    measured = [r for r in rows if r["role"] == "measure"]
    trials = defaultdict(set)
    for r in measured:
        trials[r["id"]].add(r["trial"])
    require(len(measured) == 87 and len(trials) == 29 and all(t == {0, 1, 2} for t in trials.values())
            and all(r["lang"] == "zh" for r in measured), "incomplete Chinese trial grid")
    return [tuple(r[k] for k in PAIR_FIELDS) for r in rows]


def physical(dirpath, rows, covered):
    trace = defaultdict(list)
    for item in read_rows(dirpath/"verify.jsonl"):
        trace[item["rid"]].append(item)
    if covered:
        routes = {r["rid"]: r["covered"] for r in read_rows(dirpath/"coverage.jsonl")}
    measured, warm, records = Counter(), Counter(), []
    for row in rows:
        rid = row["meta"]["id"]
        launches = trace.pop(rid, [])
        audit = audit_request(row["meta"], launches)
        if covered:
            require(all(r["qsa_covered"] is routes[rid] and r["qsa_graph_width"] == r["width"]
                        for r in launches), "four-graph route or width mismatch")
        role = row["role"]
        records.append(dict(rid=rid, role=role, id=row["id"], trial=row["trial"], **audit))
        (measured if role == "measure" else warm).update(audit)
    rebuilt = dict(requests=87, counts=dict(measured), checked_warmup_and_boundary=dict(warm),
                   records=records, other_trace_requests=len(trace),
                   other_trace_rows=sum(r["width"] for group in trace.values() for r in group))
    require(rebuilt == bench.load(dirpath/"physical.json") and measured["graph_launches"] == measured["launched"]
            and measured["launched"] > 0, "physical width, launch or acceptance audit differs")
    return dict(measured)


def screen(root):
    root = nonsealed(root)
    reference = root/"plain"/MODE/"greedy"
    for filename in ("manifest.json", "complete.json", "raw.jsonl"):
        nonsealed(reference/filename)
    baseline, _, _ = checked(reference)
    require(baseline["mode"] == MODE and baseline["draft_sha256"] == WEIGHTS
            and baseline["schedule_sha256"] == SCHEDULE and not baseline["resolved"]["disable_overlap_schedule"],
            "unexpected reference weight, scheduler or schedule")
    grid = measured_grid(list(read_rows(reference/"raw.jsonl")))
    ranked, skipped = [], []
    for file in sorted((root/"variants").glob("*/"+PRESET)):
        plan = bench.load(nonsealed(file))
        directory = file.parent
        ident = dict(name=directory.name, preset=str(file.relative_to(root)), preset_sha256=bench.sha(file))
        reason = excluded(plan)
        if reason:
            skipped.append(dict(**ident, reason=reason))
            continue
        folder = directory/MODE/"greedy"
        flags, patches, source = plan["flags"], plan["patches"], plan["source"]
        dynamic, covered = "dynamic" in patches, flags.get("SGLANG_Q4_COVER_TRACE") == "enabled"
        files = [folder/"complete.json", folder/"manifest.json", folder/"raw.jsonl", directory/COMPARISON]
        if covered:
            files.extend(directory/n for n in ("coverage.jsonl", "routes.json"))
        if dynamic:
            files.extend(directory/n for n in ("verify.jsonl", "physical.json"))
        missing = [str(p.relative_to(directory)) for p in files if not p.is_file()]
        if missing:
            skipped.append(dict(**ident, reason="incomplete evidence", missing=missing))
            continue
        for evidence in files:
            nonsealed(evidence)
        data = bench.load(folder/"manifest.json")
        require(data["split"] == "validation" and data["freeze"] is None, "unexpected ledger split")
        require(data["mode"] == MODE and data["server_json_sha256"] == baseline["server_json_sha256"]
                and data["hardware"]["engine_source"] == source
                and all(re.fullmatch("[a-f0-9]{64}", v) for v in source.values())
                and source["variant/flags"] == digest(flags), "preset source or runtime flags differ")
        require(len(patches) == len(set(patches)) and bool(source["variant/base-python"])
                and bool(source["variant/runner"]), "invalid patch inventory")
        modules = baseline["hardware"]["engine_source"].copy()
        for name in patches:
            require(re.fullmatch(r"[a-z0-9-]+", name) and source["variant/"+name] ==
                    bench.sha(ROOT/"patches"/f"sglang-{name}.patch"), "patch checksum differs")
            lock = bench.load(ROOT/"patches"/f"sglang-{name}.json")
            require(lock["patch_sha256"] == source["variant/"+name], "patch manifest differs")
            modules.update({k.removeprefix("python/sglang/srt/"): v["after"] for k, v in lock["files"].items()})
        require(modules == {k: v for k, v in source.items() if not k.startswith("variant/")},
                "resolved engine modules differ from the base and patch inventory")
        receipt = bench.load(folder/"complete.json")
        require(receipt["manifest_sha256"] == bench.sha(folder/"manifest.json")
                and receipt["raw_sha256"] == bench.sha(folder/"raw.jsonl"), "completion checksum differs")
        saved = bench.load(directory/COMPARISON)
        require(saved["candidate"] == dict(mode=MODE, weights=WEIGHTS,
                    complete_sha256=bench.sha(folder/"complete.json"),
                    manifest_sha256=receipt["manifest_sha256"], raw_sha256=receipt["raw_sha256"]),
                "saved evidence hashes or weights differ")
        raw = list(read_rows(folder/"raw.jsonl"))
        absent = sorted({k for r in raw if len(r["output_ids"]) > 1 for k in bench.COUNTERS
                         if r["meta"].get(k) is None})
        if absent:
            skipped.append(dict(**ident, reason="incomplete verification counters", missing=absent))
            continue
        require(saved["draws"] == 2000, "unexpected bootstrap plan")
        recomputed = compare(folder, reference, draws=2000)
        require(saved == recomputed and saved["scope"] == "runtime" and saved["candidate"]["weights"] == WEIGHTS,
                f"comparison or measured weights differ in {directory.name}")
        require(measured_grid(raw) == grid, "warmup, request grid or prompt digest differs")
        if covered:
            require(cover_qsa.audit(directory/"coverage.jsonl", folder/"raw.jsonl") ==
                    bench.load(directory/"routes.json"), "full coverage route audit differs")
        stats = saved["candidate_stats"]
        result = dict(**ident, tokens_s=stats["tokens_s"], al=stats["al"], outputs=stats["outputs"],
                      seconds=stats["seconds"], verifies=stats["verifies"],
                      source_sha256=digest(source), weights_sha256=WEIGHTS, patches=patches,
                      speedup_ci95=saved["paired"]["speedup_ci95"],
                      files_sha256={str(p.relative_to(directory)): bench.sha(p) for p in files})
        if dynamic:
            result["physical"] = physical(directory, raw, covered)
        ranked.append(result)
    require(ranked, "no completed eligible engines")
    ranked.sort(key=lambda x: (-x["tokens_s"], x["name"]))
    return dict(schema="qwen4-engine-screen/v1", split="validation", lang="zh", mode=MODE,
                prompts=29, repeats=3, cap=128, weights_sha256=WEIGHTS, prompts_sha256=PROMPTS,
                schedule_sha256=SCHEDULE, reference={p: bench.sha(reference/p) for p in
                    ("raw.jsonl", "manifest.json", "complete.json")}, first_choice=ranked[0]["name"],
                rule="Highest pooled output tokens divided by pooled end-to-end seconds. Break equal rates by name.",
                selection_bias="中文验证集反复用于引擎搜索。配对区间按题抽样，未校正多次比较和运行顺序。"
                               "该排名仅覆盖此权重、此设备和本次中文贪心请求。",
                ranking=ranked, excluded=skipped)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT/"evidence/engine")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = screen(args.root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.out, result)
    print(result["first_choice"], result["ranking"][0]["tokens_s"], "tok/s")


if __name__ == "__main__":
    main()
