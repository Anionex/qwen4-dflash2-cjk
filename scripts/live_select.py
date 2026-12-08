"""Build a C training index from one committed live bank and audit actual exposure."""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace

import bench
import data_audit as audit
import supervision
from common import LOCK, ROOT, TAPS, atomic_json, read_rows, token_hash, tokenizer
from continuation_audit import nonsealed
from fetch import valid
from train_groups import BUCKETS
from train_prefix import coverage


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def validation_exclusions(path):
    """The other machine owns the validation tensors. Never follow their paths."""
    ids, streams, prompts = set(), set(), set()
    for row in read_rows(nonsealed(path)):
        key, stream = row["id"], row["input_sha256"]
        require(key and key not in ids and re.fullmatch("[a-f0-9]{64}", stream) and stream not in streams,
                "duplicate or invalid validation ID / input fingerprint")
        ids.add(key)
        streams.add(stream)
        if "prompt_sha256" in row:
            prompt = row["prompt_sha256"]
            require(re.fullmatch("[a-f0-9]{64}", prompt), "invalid validation prompt fingerprint")
            prompts.add(prompt)
    require(ids, "empty validation manifest")
    return ids, streams, prompts


def verify_bank(a):
    import live_capture as live
    import teacher

    bank = a.bank
    recipe = bench.load(nonsealed(bank/"recipe.json"))
    f = recipe["fields"]
    engine = f["engine"]
    sampling = dict(bench.params("greedy", a.max_tokens, natural=True), skip_special_tokens=False)
    _, weights, config = bench.locked_draft("incoai")
    cfg = nonsealed(a.draft/"config.json")
    require(f["schema"] == live.SCHEMA and live.signature(f) == recipe["sha256"]
            and f["split"] == "train" and f["sampling"] == sampling
            and f["teacher"] == LOCK["teacher"]["revision"] and f["tap_ids"] == list(TAPS)
            and f["draft_revision"] == LOCK["incoai"]["revision"] and valid(cfg, config)
            and f["draft"] == dict(weights_sha256=weights, config_sha256=bench.sha(cfg)),
            "expected one locked greedy training recipe with the requested cap")
    require(bench.algorithm(engine["speculative_algorithm"]) == "DFLASH"
            and bench.dflash_width(engine) == live.WIDTH and engine["chunked_prefill_size"] == -1
            and not engine.get("allow_auto_truncate") and engine["context_length"] <= 32768
            and engine["dtype"] == "bfloat16" and engine["kv_cache_dtype"] == "bf16"
            and all(engine.get(k) == v for k, v in bench.FIXED.items() if k != "context_length"),
            "unexpected live engine settings")
    require(a.bindings.is_file(), "supply the existing frozen bindings")
    teacher.extract_bindings(a.teacher, a.bindings, reuse=True)
    tok = tokenizer(a.teacher)
    require(f["prompts_sha256"] == bench.sha(a.prompts), "different prompt file")
    select = SimpleNamespace(prompts=a.prompts, data=a.data, ids=None, limit=None,
                             split="train", max_tokens=a.max_tokens)
    rows = live.select_prompts(select, tok, engine["context_length"])
    require(f["plan"] == [[x["id"], token_hash(x["prompt_ids"])] for x in rows],
            "live bank does not cover the exact ordered training prompt file")
    val_ids, val_inputs, val_prompts = validation_exclusions(a.val)
    require(not any(key in val_ids or prompt in val_prompts for key, prompt in f["plan"]),
            "training ID or prompt overlaps validation")
    for name in ("taps", "records", "responses.jsonl", "aligned.jsonl", "qa.jsonl", "features.jsonl", "summary.json"):
        nonsealed(bank/name)
    # Same receipt/file checks and final export comparison as live_capture.verify.
    # Retain the already verified per-file SHA instead of hashing each large tap twice.
    records, features, info = [], {}, {}
    seen = set()
    for i, expected in enumerate(rows):
        rec = live.receipt(bank, i, recipe)
        row, qa = rec["response"], rec["qa"]
        key = row["id"]
        require(all(row[k] == expected[k] for k in ("prompt", "lang", "scenario", "prompt_ids"))
                and tok.decode(row["output_ids"]) == row["text"]
                and tok.decode(row["output_ids"][:qa["kept"]]) == rec["aligned_text"],
                "changed prompt or decoded continuation for " + key)
        stream = qa["input_sha256"]
        require(stream not in val_inputs and stream not in seen, "duplicate or validation input fingerprint")
        seen.add(stream)
        if rec["feature"]:
            item = rec["feature"]["index"]
            path = nonsealed(bank/item["path"])
            require(item["input_sha256"] == stream and item["recipe"] == recipe["sha256"]
                    and path == bank/"taps"/(stream + ".safetensors"), "feature outside this live bank")
            features[key] = dict(item, feature_sha256=rec["feature"]["sha256"],
                                 prompt_sha256=qa["prompt_sha256"])
        info[key] = dict(id=key, lang=row["lang"], raw_tokens=qa["output_tokens"], kept=qa["kept"],
                         raw_response_lang=qa["response_lang"], raw_stream_lang=qa["stream_lang"],
                         excluded=qa["excluded"])
        records.append(rec)
    capture = live.export(bank, recipe, records, verify=True)
    origin = dict(recipe=recipe["sha256"], teacher=f["teacher"], draft_revision=f["draft_revision"],
                  draft=f["draft"], sampling=sampling, prompts_sha256=f["prompts_sha256"],
                  validation_rows=len(val_ids), validation_prompt_hashes=len(val_prompts))
    return origin, capture, info, features


def margins(cells, field):
    """Token marginals and within-context shares for a single, explicit denominator."""
    langs = {k: sum(cells[b+"/"+k][field] for b in audit.BUCKETS) for k in audit.LANGS}
    buckets = {b: sum(cells[b+"/"+k][field] for k in audit.LANGS) for b in audit.BUCKETS}
    total = sum(langs.values())
    require(total > 0, "no supervision to summarize")
    return dict(tokens=total, language_tokens=langs, bucket_tokens=buckets,
                language_share={k: v/total for k, v in langs.items()},
                bucket_share={k: v/total for k, v in buckets.items()},
                language_share_in_bucket={b: {k: cells[b+"/"+k][field]/n for k in audit.LANGS} if n else None
                                          for b, n in buckets.items()})


def all_pool(rows):
    cells = {b+"/"+k: dict(records=0, selected=0, prompt_tokens=0)
             for b in audit.BUCKETS for k in audit.LANGS}
    for row in rows:
        cell = cells[row["bucket"]+"/"+row["lang"]]
        cell["records"] += 1
        cell["selected"] += row["kept"]
        cell["prompt_tokens"] += row["prompt_tokens"]
    missing = [k for k, cell in cells.items() if not cell["selected"]]
    require(not missing, f"no complete 15-cell selection: missing={missing}")
    mix = margins(cells, "selected")
    return dict(policy="all-eligible", selected=len(rows), tokens=mix["tokens"], cells=cells,
                pool=dict(scope="Distinct aligned answers in the eligible pool, before scheduling.", **mix))


def usage(groups, selection, scope):
    """Keep selection, repeated visits and the distinct subset reached by a run separate."""
    cells = {}
    for label, b in zip(audit.BUCKETS, BUCKETS, strict=True):
        for lang in audit.LANGS:
            key = label+"/"+lang
            pool = selection["cells"][key]
            group = groups.get(b+"/"+lang, {})
            row = {k: group.get(k, 0) for k in ("visits", "unique_samples", "anchors", "unique_anchors",
                   "unique_response_tokens", "supervised_tokens", "prediction_slots", "unique_predicted_positions")}
            row.update(unused_samples=pool["records"] - row["unique_samples"],
                       unused_response_tokens=pool["selected"] - row["unique_response_tokens"])
            require(min(row.values()) >= 0 and row["unique_samples"] <= row["visits"]
                    and row["unique_response_tokens"] <= row["supervised_tokens"], "impossible exposure for " + key)
            cells[key] = row
    totals = {k: sum(x[k] for x in cells.values()) for k in next(iter(cells.values()))}
    require(all(groups["all"][k] == v for k, v in totals.items() if not k.startswith("unused_")),
            "language/context exposure does not sum to the run totals")
    return dict(scope=scope, target_language_share_in_each_bucket=audit.parse_mix(audit.DEFAULT_MIX),
                target_bucket_share=audit.parse_bucket_mix("60,25,15"), totals=totals, cells=cells,
                with_reuse=margins(cells, "supervised_tokens"),
                distinct_visited=margins(cells, "unique_response_tokens"))


def select(a, info):
    # Bucket the exact input available to the draft. The raw bonus can lack a tap.
    rows, pools = audit.audit([a.bank/"aligned.jsonl"], a.prompts, a.min_tokens)
    by_id = {r["id"]: r for r in rows}
    for key, qa in info.items():
        if qa["excluded"]:
            by_id[key] = dict(qa, rejected=[qa["excluded"]])
            continue
        row = by_id[key]
        require(row["tokens"] == qa["kept"], "aligned supervision count changed")
        row.update(qa)
        for field in ("raw_response_lang", "raw_stream_lang"):
            if row[field] != row["lang"]:
                row["rejected"].append(field)
    eligible = {lang: [x for x in seq if not by_id[x["id"]]["rejected"]] for lang, seq in pools.items()}
    if getattr(a, "all_eligible", False):
        ids = [k for k in info if not by_id[k]["rejected"]]
        selected = {x["id"] for seq in eligible.values() for x in seq}
        require(set(ids) == selected, "incomplete eligible pool")
        stats = all_pool([by_id[k] for k in ids])
    else:
        picked, stats = audit.choose(eligible, audit.parse_mix(audit.DEFAULT_MIX), a.tokens,
                                     audit.parse_bucket_mix("60,25,15"))
        require(picked and not stats["missing_cells"], "no complete 15-cell selection: "
                f"missing={stats['missing_cells']} minimum_tokens={stats['minimum_cover_tokens']}")
        ids = [r["id"] for r in picked]
        selected = set(ids)
        require(len(ids) == len(selected) and stats["tokens"] <= stats["common_budget"] <= a.tokens,
                "repeated samples or excess supervision")
    rows = [dict(by_id[k], selected=k in selected) for k in info]
    stats.update(min_tokens=a.min_tokens, accepted=sum(not x["rejected"] for x in rows),
                 eligible_tokens=sum(x["kept"] for x in rows if not x["rejected"]),
                 rejected_reasons=Counter(reason for x in rows for reason in x["rejected"]),
                 language_checks={k: Counter(f'{x["lang"]}->{x[k]}' for x in rows if k in x)
                                  for k in ("stream_lang", "response_lang", "raw_stream_lang", "raw_response_lang")})
    return ids, rows, stats


def forecast(a, index):
    from convert import draft_config
    from train_data import index_records
    from train_schedule import digest, schedule

    cfg = draft_config()
    records = index_records(index, cfg)
    for rec, row in zip(records, read_rows(index), strict=True):
        require((rec.ids_hash, rec.length, rec.supervised) ==
                (row["input_sha256"], row["tokens"], row["assistant_tokens"]), "training index disagrees with tap")
    options = dict(arm="C", batch=a.batch, anchors=a.anchors, seed=a.seed, anchor_budget=a.anchor_budget,
                   steps=math.ceil(a.anchor_budget / (a.anchors * a.batch)))
    if a.anchor_prefix is not None:
        options["anchor_prefix"] = a.anchor_prefix
    plan = schedule(records, SimpleNamespace(**options), cfg)
    groups = coverage(plan, a.anchor_prefix or 128, options)["groups"]
    for key, counts in supervision.exposure(plan).items():
        require(counts["unique_predicted_positions"] == groups[key]["unique_label_positions"],
                "exposure implementations disagree")
        groups[key] = dict(groups[key], **counts)
    require(groups["all"]["anchors"] == a.anchor_budget, "anchor budget mismatch")
    return dict(options=options, schedule_sha256=digest(plan), groups=groups,
                diagnostic_prefix=a.anchor_prefix or 128, scope="planned, with reuse")


def build(a):
    require(not a.out.exists(), "use a new output directory")
    origin, capture, info, features = verify_bank(a)
    ids, rows, stats = select(a, info)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.out.parent, prefix=".live-select-") as scratch:
        stage = Path(scratch)
        index = stage/"C.jsonl"
        items = [dict(features[k], path=os.path.relpath(a.bank/features[k]["path"], stage)) for k in ids]
        require(sum(r["assistant_tokens"] for r in items) == stats["tokens"], "invalid quota accounting")
        stats["prompt_tokens"] = sum(r["prompt_tokens"] for r in items)
        stats["input_tokens"] = sum(r["tokens"] for r in items)
        audit.write_jsonl(index, items)
        audit.write_jsonl(stage/"audit.jsonl", rows)
        planned = forecast(a, index)
        if stats.get("policy") == "all-eligible":
            require(stats["selected"] == stats["accepted"] and stats["tokens"] == stats["eligible_tokens"],
                    "eligible records dropped from the training index")
            planned["usage"] = usage(planned["groups"], stats, "Planned visits from the C schedule.")
        hashes = dict(train=bench.sha(index), val=bench.sha(a.val), bindings=bench.sha(a.bindings),
                      config=bench.sha(ROOT/"configs/draft.yaml"), init=origin["draft"]["weights_sha256"],
                      base=LOCK["original"]["files"]["model.safetensors"]["sha256"],
                      audit=bench.sha(stage/"audit.jsonl"))
        result = dict(schema="live-select/v1", origin=origin, capture=capture, selection=stats,
                      sha256=hashes, planned=planned)
        atomic_json(stage/"summary.json", result)
        stage.rename(a.out)
    return result


def check(a):
    """Use only manifests and run logs unless explicitly rehashing selected training features."""
    summary = bench.load(nonsealed(a.out/"summary.json"))
    index = nonsealed(a.out/"C.jsonl")
    run = bench.load(nonsealed(a.run/"run.json"))
    hashes = summary["sha256"]
    require(summary["schema"] == "live-select/v1" and bench.sha(index) == hashes["train"]
            and all(run["sha256"][k] == hashes[k] for k in ("base", "config", "train", "bindings", "init"))
            and run["sha256"].get("val", hashes["val"]) == hashes["val"]
            and run["options"]["arm"] == "C" and run["schedule_sha256"] == summary["planned"]["schedule_sha256"],
            "training data, model fingerprints or schedule differ from the planned run")
    if a.hash_features:
        for r in read_rows(index):
            path = nonsealed(index.parent/r["path"])
            require(path.name == r["input_sha256"] + ".safetensors" and bench.sha(path) == r["feature_sha256"],
                    "changed selected feature for " + r["id"])
    result = supervision.report(a.run, a.step)
    selection = summary["selection"]
    if selection.get("policy") == "all-eligible":
        ledger = nonsealed(a.out/"audit.jsonl")
        require(bench.sha(ledger) == hashes["audit"], "changed selection audit")
        audited = list(read_rows(ledger))
        eligible = [r for r in audited if not r["rejected"]]
        inventory = all_pool(eligible)
        require(all(r["selected"] == (not r["rejected"]) for r in audited)
                and all(selection[k] == v for k, v in inventory.items())
                and selection["selected"] == selection["accepted"]
                and selection["tokens"] == selection["eligible_tokens"]
                and [(r["id"], r["lang"], r["kept"], r["prompt_tokens"]) for r in eligible] ==
                    [(r["id"], r["lang"], r["assistant_tokens"], r["prompt_tokens"]) for r in read_rows(index)],
                "selection does not match the complete eligible pool")
        result["pool"] = inventory
        result["usage"] = usage(result["groups"], selection, "Executed visits through the requested step.")
    if result["step"] == summary["planned"]["options"]["steps"]:
        expected = summary["planned"]["groups"]
        require(result["groups"].keys() == expected.keys() and all(
            v == expected[k][name] for k, g in result["groups"].items() for name, v in g.items()),
            "executed exposure differs from the forecast")
    result.update(train_sha256=hashes["train"], recipe=summary["origin"]["recipe"],
                  feature_bytes_rechecked=a.hash_features, validation_tensors_read=False)
    return result


def args_for(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", nargs="?", choices=("build", "check"), default="build")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bank", type=Path)
    p.add_argument("--prompts", type=Path, default=Path("work/pilot/prompts/training.jsonl"))
    p.add_argument("--val", type=Path, default=Path("work/pilot/indices/val.jsonl"))
    p.add_argument("--teacher", type=Path, default=Path("models/teacher"))
    p.add_argument("--draft", type=Path, default=Path("models/incoai"))
    p.add_argument("--bindings", type=Path, default=Path("work/bindings.safetensors"))
    p.add_argument("--data", type=Path, default=ROOT/"data")
    policy = p.add_mutually_exclusive_group()
    policy.add_argument("--tokens", type=int, default=100000, help="Hard cap on selected aligned answer tokens")
    policy.add_argument("--all-eligible", action="store_true",
                        help="Keep every audited training answer. Control token shares only in the C schedule.")
    p.add_argument("--max-tokens", type=int, default=192, help="Expected generation cap in the bank")
    p.add_argument("--min-tokens", type=int, default=16)
    p.add_argument("--anchor-budget", type=int, default=38400)
    p.add_argument("--anchors", type=int, default=48)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--anchor-prefix", type=int)
    p.add_argument("--run", type=Path)
    p.add_argument("--step", type=int)
    p.add_argument("--report", type=Path)
    p.add_argument("--hash-features", action="store_true", help="Rehash selected training taps during check")
    a = p.parse_args(argv)
    if a.command == "build" and (not a.bank or a.run or a.step is not None or a.hash_features or a.report):
        p.error("build needs --bank, run checks use the check subcommand")
    if a.command == "check" and (not a.run or a.all_eligible):
        p.error("check needs --run and reads the selection policy from summary.json")
    if (min(a.tokens, a.anchor_budget, a.anchors, a.batch) < 1 or not 2 <= a.min_tokens <= a.max_tokens
            or (a.anchor_prefix is not None and a.anchor_prefix < 1)):
        p.error("invalid token or anchor budget")
    for key, value in vars(a).items():
        if isinstance(value, Path):
            setattr(a, key, nonsealed(value))
    return a


def main(argv=None):
    a = args_for(argv)
    if a.command == "build":
        result = build(a)
        print(json.dumps(dict(selected=result["selection"]["selected"], tokens=result["selection"]["tokens"],
                              schedule_sha256=result["planned"]["schedule_sha256"],
                              planned=result["planned"]["groups"]["all"])))
    else:
        result = check(a)
        if a.report:
            require(not a.report.exists(), "use a new report path")
            atomic_json(a.report, result)
        print(json.dumps(result if not a.report else result["groups"]["all"]))


if __name__ == "__main__":
    main()
