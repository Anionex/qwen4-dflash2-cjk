"""Audit the redacted 2x2 engine/weights grid and estimate paired prompt-level effects."""
import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import random
import re

import numpy as np

import bench
import bench_report as report
from common import LOCK, ROOT, atomic_json, read_rows
import freeze
from select_online import PROMPTS


ENGINES = ("plain", "optimized")
DRAFTS = ("incoai", "candidate")
CELLS = tuple(f"{engine}/{mode}" for engine in ENGINES for mode in DRAFTS)
SEED = 20261209
TRIALS = 3
CAP = 128
# The config in evidence/online/incoai/greedy/manifest.json was checked by bench.configure
# against the Git blob in models.lock.json. That file lock does not contain a SHA-256.
INCOAI_CONFIG = "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f"
DRAFT_FIELDS = ("draft_sha256", "draft_config_sha256", "server_json_sha256")
PAIR_FIELDS = ("seq", "role", "id", "trial", "lang", "scenario", "suite", "benchmark",
               "prompt_sha256", "input_tokens", "params")
EDGES = {"weights_plain": (1, 0), "weights_optimized": (3, 2),
         "engine_incoai": (2, 0), "engine_candidate": (3, 1), "joint": (3, 0)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(obj):
    return freeze.digest(freeze.canonical(obj))


def hashed(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)


def check_identity(meta, candidate, ordered):
    """Verify only public metadata and redacted IDs. Never open a prompt file."""
    if meta["split"] == "validation":
        require(meta["freeze"] is None and meta["prompts_sha256"] == PROMPTS, "wrong validation identity")
        known_meta, known = report.completed(ROOT/"evidence/online/incoai/greedy")
        require(known_meta["prompts_sha256"] == PROMPTS and len(ordered) == 98,
                "wrong validation inventory")
        fields = PAIR_FIELDS[4:-1]
        expected = {i: tuple(r[k] for k in fields) for (i, t), r in known.items() if t == 0}
        require({r["id"]: tuple(r[k] for k in fields) for r in ordered} == expected,
                "validation prompts differ from the registered public ledger")
        return None
    final = meta["freeze"]
    require(meta["split"] == "test" and isinstance(final, dict), "missing test freeze")
    proof = {k: v for k, v in final.items() if k != "freeze_sha256"}
    lock = {k: v for k, v in proof.items() if k not in ("lock_sha256", "test_rows", "test_sha256", "subsets")}
    require(final["freeze_sha256"] == digest(proof) and final["lock_sha256"] == digest(lock),
            "invalid freeze checksum")
    freeze.check_seal(lock)
    require(final["test_rows"] == len(ordered) == 200 and final["test_sha256"] == meta["prompts_sha256"]
            and (final["candidate_sha256"], final["config_sha256"]) == candidate[:2],
            "candidate or input differs from freeze")
    require(set(final["subsets"]) == set(lock["quotas"]), "incomplete subset commitments")
    for name in ("all", *freeze.SOURCES):
        sub = ordered if name == "all" else [r for r in ordered if r["suite"] == name]
        require(final["subsets"][name] == dict(rows=len(sub), ids_sha256=freeze.digest(
            freeze.id_bytes(r["id"] for r in sub))), "wrong frozen prompt IDs or order")
        if name != "all":
            spec = lock["sources"][name]
            require(Counter(r["lang"] for r in sub) == spec["languages"]
                    and Counter(r["scenario"] for r in sub) == spec["scenarios"],
                    "frozen suite strata changed")
    return final["freeze_sha256"]


def plan(meta, records):
    n = {"test": 200, "validation": 98}.get(meta["split"])
    require(n and len(records) == n*TRIALS+TRIALS+3, "expected the full three-repeat grid")
    ordered, offset = [], 0
    for trial in range(TRIALS):
        headers = [("warmup", CAP)] + ([("boundary", k) for k in (1, 2, 9)] if trial == 0 else [])
        for role, limit in headers:
            row = records[offset]
            require((row["role"], row["trial"], row["params"]) ==
                    (role, trial, bench.params("greedy", limit)), "warmup or boundary schedule changed")
            offset += 1
        part = records[offset:offset+n]
        offset += n
        indices = list(range(n))
        random.Random(bench.FIXED["random_seed"] + trial).shuffle(indices)
        if trial == 0:
            ordered = [row for _, row in sorted(zip(indices, part))]
            require(len({r["id"] for r in ordered}) == len({r["prompt_sha256"] for r in ordered}) == n,
                    "duplicate prompts or fingerprints")
        for row, index in zip(part, indices, strict=True):
            require(row["role"] == "measure" and type(row["trial"]) is int and row["trial"] == trial
                    and row["params"] == bench.params("greedy", CAP, natural=True)
                    and row["input_tokens"]+CAP <= meta["resolved"]["context_length"]
                    and row["suite"] in freeze.SOURCES and row["lang"] in freeze.LANGS
                    and bool(row["benchmark"]) == (row["suite"] == "public")
                    and all(row[k] == ordered[index][k] for k in ("id", *PAIR_FIELDS[4:])),
                    "invalid greedy prompt order, stratum or parameters")
    return ordered


def read_grid(root):
    runs, sources, drafts, ledgers = {}, {}, {}, {}
    original_hashes = set()
    common = schedule = None
    for label in CELLS:
        engine, mode = label.split("/")
        folder = root/label/"greedy"
        end = bench.load(folder/"complete.json")
        require(hashed(end.get("redaction", {}).get("source_complete_sha256")),
                "expected bench_report.public_copy ledgers")
        meta, rows = report.completed(folder)
        original_hashes.add(end["redaction"]["source_raw_sha256"])
        require((meta["mode"], meta["phase"], meta["algorithm"], meta["width"], meta["stopping"]) ==
                (mode, "greedy", "DFLASH", 8, "natural_eos_or_cap") and meta["target"] == LOCK["teacher"]["revision"],
                "unexpected mode, target or evaluation plan")
        settings, hardware = meta["resolved"], dict(meta["hardware"])
        source = hardware.pop("engine_source")
        warm = meta.get("prewarm", {})
        require(warm.get("source_sha256") == bench.PREWARM_SHA
                and warm.get("input_tokens") == list(bench.PREWARM_LENGTHS)
                and warm.get("seed") == bench.FIXED["random_seed"]
                and warm.get("params") == bench.params("greedy", bench.PREWARM_LIMIT)
                and len(warm.get("prompt_sha256", [])) == len(bench.PREWARM_LENGTHS)
                and all(hashed(v) for v in warm["prompt_sha256"]), "wrong prewarm plan")
        require(source and all(hashed(v) for v in source.values()) and hashed(hardware["gpu_uuid_hash"])
                and set(bench.FIELDS) <= settings.keys()
                and all(settings[k] == v for k, v in dict(bench.FIXED, context_length=32768,
                    speculative_algorithm="DFLASH", speculative_dflash_block_size=8,
                    speculative_num_draft_tokens=8, speculative_use_block_verification=True,
                    speculative_accept_threshold_single=1., speculative_accept_threshold_acc=1.).items()),
                "missing hardware, engine source or fixed verify settings")
        require(source == sources.setdefault(engine, source), "engine_source differs within engine")
        draft = tuple(meta[k] for k in DRAFT_FIELDS)
        require(all(hashed(x) for x in (*draft, meta["prompts_sha256"], meta["schedule_sha256"]))
                and draft == drafts.setdefault(mode, draft), "draft, serving config or server JSON changed")
        env = {k: v for k, v in meta.items() if k not in ("mode", "hardware", *DRAFT_FIELDS)}
        env["hardware"] = hardware
        records = list(read_rows(folder/"raw.jsonl"))
        paired = [tuple(r[k] for k in PAIR_FIELDS) for r in records]
        if common is None:
            common, schedule = env, paired
            ordered = plan(meta, records)
        require(common == env, "settings, hardware, freeze, prewarm or schedule differ")
        require(schedule == paired, "unpaired raw prompts, order or generation parameters")
        runs[label] = rows
        ledgers[label] = {"manifest_sha256": end["manifest_sha256"], "raw_sha256": end["raw_sha256"],
                          "complete_sha256": bench.sha(folder/"complete.json")}
    require(len(original_hashes) == len({v["raw_sha256"] for v in ledgers.values()}) == len(CELLS),
            "each cell needs a distinct measured ledger")
    require(sources["plain"] != sources["optimized"], "no engine contrast")
    for key in ("variant/base-python", "study/runner", "study/patcher", "study/preset"):
        require(sources["plain"].get(key) == sources["optimized"].get(key),
                "study runner, preset or base engine changed")
    require(drafts["incoai"][:2] == (bench.locked_draft("incoai")[1], INCOAI_CONFIG)
            and drafts["candidate"][0] != drafts["incoai"][0], "wrong IncoAI or no weight contrast")
    frozen = check_identity(common, drafts["candidate"], ordered)
    evidence = dict(ledgers=ledgers, freeze_sha256=frozen, environment_sha256=digest(common),
                    engine_source_sha256={e: digest(s) for e, s in sources.items()},
                    draft_sha256={m: h[0] for m, h in drafts.items()},
                    config_sha256={m: h[1] for m, h in drafts.items()},
                    target=common["target"], prompts_sha256=common["prompts_sha256"],
                    schedule_sha256=common["schedule_sha256"])
    return common["split"], runs, evidence


@lru_cache(maxsize=32)
def draws(n, iterations):
    """Same seeded paired prompt bootstrap as bench_report.paired, shared across all four cells."""
    rng = random.Random(SEED)
    return np.asarray([rng.choices(range(n), k=n) for _ in range(iterations)], dtype=np.int32)


def contrasts(values):
    pairs = {name: values[:, a]/values[:, b] for name, (a, b) in EDGES.items()}
    return pairs | dict(weights_main=np.sqrt(pairs["weights_plain"]*pairs["weights_optimized"]),
                        engine_main=np.sqrt(pairs["engine_incoai"]*pairs["engine_candidate"]),
                        interaction=pairs["weights_optimized"]/pairs["weights_plain"])


def effects(rows, iterations):
    """Rows have axes [prompt, trial, cell, (output, ns, verified output, verifies)]."""
    n = len(rows)
    clusters = rows.sum(axis=1)
    totals = [clusters.sum(axis=0, keepdims=True), rows.sum(axis=0)]
    if n > 1:
        totals.append(clusters[draws(n, iterations)].sum(axis=1))
    tokens, elapsed, verified, verifies = np.concatenate(totals).transpose(2, 0, 1).astype(float)
    al = np.divide(verified, verifies, out=np.full_like(verified, np.nan), where=verifies > 0)
    results = {}
    for metric, values in (("speedup", tokens/elapsed), ("latency_speedup", 1/elapsed), ("al_ratio", al)):
        for name, ratios in contrasts(values).items():
            out = results.setdefault(name, {})
            point = float(ratios[0]) if np.isfinite(ratios[0]) else None
            repeats = [float(x) for x in ratios[1:1+TRIALS] if np.isfinite(x)]
            boot = ratios[1+TRIALS:]
            valid = np.sort(boot[np.isfinite(boot)])
            out[metric] = point
            out[metric+"_ci95"] = ([float(valid[int((len(valid)-1)*p)]) for p in (.025, .975)]
                                  if len(valid) else None)
            out["paired_repeat_"+metric] = report.spread(repeats) if repeats else None
            if metric == "al_ratio":
                out["al_bootstrap_valid"] = len(valid)
            if metric != "latency_speedup":
                out[("speed" if metric == "speedup" else "al")+"_delta_pct"] = (
                    100*(point-1) if point is not None else None)
    return results


def group(runs, ids, iterations):
    keys = [(i, t) for i in ids for t in range(TRIALS)]
    metrics, tensor = {}, []
    for label, mapping in runs.items():
        rows = [mapping[k] for k in keys]
        stats = report.summarize(rows)
        metrics[label] = {k: stats[k] for k in ("tokens_s", "al", "seconds", "outputs", "verifies",
            "mean_e2e_ms", "prefill_only_requests", "prompts_with_output_changes", "repeated_tokens_s",
            "repeated_al", "stopped_eos", "stopped_length")}
        tensor.append([(len(r["output_ids"]), r["elapsed_ns"],
                        len(r["output_ids"]) if r["audit"]["verify"] else 0, r["audit"]["verify"]) for r in rows])
    data = np.asarray(tensor, dtype=np.int64).reshape(4, len(ids), TRIALS, 4).transpose(1, 2, 0, 3)
    return dict(prompts=len(ids), requests=len(keys), metrics=metrics, effects=effects(data, iterations))


def summarize(root, iterations=2000):
    require(iterations > 0, "positive bootstrap count required")
    split, runs, evidence = read_grid(root)
    ref = runs[CELLS[0]]
    # Assign a prompt and all three repeats to one reference-length bucket.
    central = {i: sorted((ref[i, j] for j in range(TRIALS)), key=lambda r: len(r["output_ids"]))[1]
               for i, t in ref if t == 0}
    groups = {}
    for key, ids in report.group_keys(central).items():
        if re.fullmatch(r"(?:(?:zh|ja|ko|en|code|cjk)/)?(?:all|zh|ja|ko|en|code|cjk|public|private|"
                        r"context:(?:le4096|4097-16384|16385-32768|long)|suite:(?:original|long|public)|"
                        r"benchmark:[A-Za-z0-9_.+-]{1,48})", key):
            groups[key] = group(runs, ids, iterations)
    parity = {}
    for name, (a, b) in EDGES.items():
        p = report.parity(runs[CELLS[a]], runs[CELLS[b]])
        parity[name] = {k: p[k] for k in ("total", "identical", "first_token_differences", "length_differences")}
    regressions = {}
    for lang in ("en", "code"):
        regressions[lang] = {name: {k: v[k] for k in ("speed_delta_pct", "speedup_ci95",
                             "al_delta_pct", "al_ratio_ci95")} for name, v in groups[lang]["effects"].items()
                             if name in EDGES}
    return dict(schema="qwen4-engine-factorial/v1", split=split, phase="greedy", repeats=TRIALS,
                output_cap=CAP, bootstrap_draws=iterations, seed=SEED, evidence=evidence,
                timing="Aggregate visible outputs over Engine.generate wall time, including prefill.",
                context_groups="Plain IncoAI input plus median actual output length over three trials.",
                uncertainty="Paired percentile intervals resampling prompts with all trials and cells together.",
                parity=parity, regression_checks=regressions, groups=groups)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--iterations", default=2000, type=int)
    a = p.parse_args(argv)
    require(not any(a.out.resolve().is_relative_to((a.root/e).resolve()) for e in ENGINES),
            "refusing to overwrite an input ledger")
    result = summarize(a.root, a.iterations)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(a.out, result)
    print(json.dumps({k: {name: round(g["effects"][name]["speed_delta_pct"], 3) for name in EDGES}
                      for k, g in result["groups"].items() if k in ("all", "zh", "en", "code")}))


if __name__ == "__main__":
    main()
