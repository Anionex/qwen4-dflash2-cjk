"""Capture committed DFlash2 teacher inputs from single-request, non-held-out generation.

See live_capture.md. No SGLang checkout is modified. Output banks are private.
"""
import argparse
from collections import Counter
import fcntl
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace
import uuid

import torch
from safetensors import safe_open
from safetensors.torch import save_file

import bench
from block_parity import Trace, WIDTH, cpu, require
from common import LOCK, MASK, ROOT, TAPS, atomic_json, prompt_ids, read_rows, token_hash, tokenizer
from continuation_audit import nonsealed, observe
from pools import checked_data
from teacher import check_file
from validation_prefix import digest, evaluate_trace


SCHEMA = "qwen4-dflash2-live-committed/v1"
LAYERS = [i + 1 for i in TAPS]
SPLITS = {"train": ("train", "train_medium", "train_long"),
          "validation": ("validation", "validation_long", "validation_public")}


def one(t):
    require(t.numel() == 1, "expected one live request")
    return int(t.item())


def visible_length(tokens, cap):
    for i, t in enumerate(tokens[:cap]):
        if t in bench.EOS:
            return i + 1
    return cap if len(tokens) >= cap else None


def alignment(first, steps, emitted, cap):
    """Reconcile verify inputs [anchor, hits] with outputs [hits, bonus]."""
    committed, generated, chunks = [], [first], []
    for step in steps:
        n, path = step["commit"], step["path"]
        require(len(path) == WIDTH and type(n) is int and 1 <= n <= WIDTH
                and step["accepted"] == n-1 and step["offset"] == len(committed)
                and step["offset"] < len(emitted)-1 and path[0] == generated[-1],
                "invalid boundary, anchor or accepted prefix")
        require(all(type(t) is int and 0 <= t < 248320 for t in path + [step["bonus"]]),
                "invalid candidate or bonus ID")
        require(n == WIDTH or path[n] != step["bonus"], "greedy path stopped on a matching proposal")
        chunks.append(min(n, len(emitted)-len(committed)))
        committed.extend(path[:n])
        generated.extend(path[1:n] + [step["bonus"]])
    keep = min(len(committed), len(emitted))
    require(visible_length(generated, cap) == len(emitted) and generated[:len(emitted)] == emitted
            and committed[:keep] == emitted[:keep] and sum(chunks) == keep,
            "committed tokens or generated IDs disagree with visible output")
    return dict(kept=keep, chunks=chunks, unfed_tail=emitted[keep:],
                discarded_after_stop=len(committed)-keep,
                truncated_tail=len(generated)-len(emitted))


class LiveTrace(Trace):
    """One scheduler-side transaction. The caller validates it before indexing it."""

    def __init__(self, root, rid, prompt, cap, recipe):
        super().__init__(root)
        require(re.fullmatch(r"[0-9a-f]{32}", rid) and prompt, "unexpected request or empty prompt")
        self.rid, self.prompt, self.cap, self.recipe = rid, prompt, cap, recipe
        self.steps, self.generated = [], []

    def record(self, kw, n, path=None):
        require(self.pending is None and kw["target_hidden"].shape[-1] == 2048*len(TAPS),
                "missing block boundary or unexpected tap width")
        if path is None:
            require(self.length == 0 and n == len(self.prompt), "partial or repeated prefill")
        else:
            require(self.generated and 1 <= n <= WIDTH and len(path) == WIDTH, "bad decode block")
        self.append({k: kw[k] for k in ("positions", "target_hidden", "projected") if k in kw}, n)
        self.pending = (path, n)

    def finish_forward(self, result):
        require(self.pending is not None and one(result.new_seq_lens) == self.length,
                "missing committed rows or incorrect next sequence length")
        path, n = self.pending
        self.pending = None
        bonus = one(result.next_draft_input.bonus_tokens)
        if path is None:
            require(one(result.next_token_ids) == bonus, "prefill token differs from first anchor")
            self.generated.append(bonus)
        else:
            written = cpu(result.next_token_ids.reshape(-1)[:n]).long().tolist()
            require(one(result.accept_lens) == n and path[0] == self.generated[-1]
                    and written == path[1:n] + [bonus], "worker outputs differ from the accepted path")
            self.steps.append(dict(offset=len(self.generated)-1, path=path, commit=n,
                                   accepted=n-1, bonus=bonus))
            self.generated.extend(written)
        visible = visible_length(self.generated, self.cap)
        if visible is not None:
            self.save(self.generated[:visible])
            self.done = True
            self.chunks.clear()

    def save(self, emitted):
        a = alignment(self.generated[0], self.steps, emitted, self.cap)
        prompt_length = len(self.prompt)
        ids = self.prompt + emitted[:a["kept"]]
        key = token_hash(ids)
        if a["kept"] >= 2:
            dst = self.root / (self.rid + ".safetensors")
            tensors = dict(input_ids=torch.tensor(ids, dtype=torch.long, device="cpu"),
                           positions=self.cat("positions")[:len(ids)],
                           hidden_states=self.cat("features")[:len(ids)],
                           loss_mask=(torch.arange(len(ids), device="cpu") >= prompt_length).long())
            meta = dict(recipe=self.recipe, input_sha256=key, teacher=LOCK["teacher"]["revision"],
                        tap_ids=json.dumps(TAPS), layer_inputs=json.dumps(LAYERS),
                        chunks=json.dumps([prompt_length] + a["chunks"]),
                        positions="0..length-1", prompt_length=str(prompt_length))
            save_file(tensors, dst.with_suffix(".tmp"), metadata=meta)
            dst.with_suffix(".tmp").replace(dst)
        atomic_json(self.root / (self.rid + ".json"), dict(
            rid=self.rid, recipe=self.recipe, prompt_sha256=token_hash(self.prompt),
            input_sha256=key, first=self.generated[0], steps=self.steps))


def install(worker, root, cap, recipe):
    runner = worker.target_worker.model_runner
    require(worker.block_size == WIDTH and worker.selector is not None and not worker.draft_model.shift_label
            and list(runner.spec_aux_config.dflash_target_layer_ids) == list(TAPS)
            and list(runner.model.model.layers_to_capture) == LAYERS,
            "expected the locked five unshifted target taps and width-eight selector")
    forward = worker.forward_batch_generation
    prefill = worker._append_target_hidden_to_draft_kv_by_loc
    decode = worker._append_target_hidden_decode
    trace = None

    def on_forward(batch, *args, **kw):
        nonlocal trace
        if batch.forward_mode.is_idle():
            return forward(batch, *args, **kw)
        require(len(batch.reqs) == 1, "mixed live requests")
        rid = batch.reqs[0].rid
        if batch.forward_mode.is_extend() or batch.is_extend_in_batch:
            prompt = cpu(batch.input_ids.reshape(-1)).long().tolist()
            require((trace is None or trace.done) and list(batch.prefix_lens) == [0]
                    and list(batch.extend_lens) == [len(prompt)], "cached, interrupted or chunked prefill")
            trace = LiveTrace(root, rid, prompt, cap, recipe)
        require(trace is not None and rid == trace.rid, "unexpected decode request")
        result = forward(batch, *args, **kw)
        # Overlap scheduling can issue another block after an EOS/cap has been reached.
        if not trace.done:
            trace.finish_forward(result)
        return result

    def on_prefill(**kw):
        if kw.get("commit_lens") is None:
            trace.record(kw, one(kw["extend_lens"]))
        return prefill(**kw)

    def on_decode(**kw):
        if not trace.done:
            trace.record(kw, one(kw["commit_lens"]), cpu(worker._draft_block_tokens_buf[0]).long().tolist())
        return decode(**kw)

    worker.forward_batch_generation = on_forward
    worker._append_target_hidden_to_draft_kv_by_loc = on_prefill
    worker._append_target_hidden_decode = on_decode


def live_scheduler(root, cap, recipe, *args, **kw):
    from sglang.srt.managers import scheduler
    loop = scheduler.Scheduler.run_event_loop

    def instrumented(instance):
        install(instance.draft_worker, root, cap, recipe)
        return loop(instance)

    scheduler.Scheduler.run_event_loop = instrumented
    return scheduler.run_scheduler_process(*args, **kw)


def select_prompts(a, tok, context):
    source = nonsealed(a.prompts)
    if a.ids and a.ids.startswith("@"):
        nonsealed(Path(a.ids[1:]))
    selected = bench.select(list(read_rows(source)), a.ids)[:a.limit]
    # Require exact membership even when a local subset has been renamed.
    by_id = {row["id"]: row for row in selected}
    pending = set(by_id)
    for split in SPLITS[a.split]:
        if not pending:
            break
        nonsealed(a.data / (split + ".jsonl"))
        for ref in checked_data(a.data, split):
            ident = ref["id"]
            if ident not in pending:
                continue
            row = by_id[ident]
            require(all(row.get(k) == ref[k] for k in ("prompt", "lang", "scenario")),
                    "prompt differs from the allowed split")
            require(not any(re.match(r"(?i)^(?:test|sealed|held[-_]?out)(?:$|[_-])", str(row.get(k,"")))
                            for k in ("split", "suite", "role")), "held-out row metadata")
            ids = prompt_ids(tok, row["prompt"])
            for expected in (ref, row):
                require(expected.get("prompt_ids", ids) == ids and expected.get("prompt_tokens", len(ids)) == len(ids)
                        and expected.get("prompt_sha256", token_hash(ids)) == token_hash(ids), "prompt IDs changed")
            require(len(ids) + a.max_tokens + WIDTH <= context, f"{ident} would exceed context, refusing truncation")
            row["prompt_ids"] = ids
            pending.remove(ident)
    require(selected and not pending, f"unverified {a.split} prompt IDs: {sorted(pending)}")
    require(len({token_hash(r["prompt_ids"]) for r in selected}) == len(selected), "duplicate prompt tokens")
    return selected


def signature(fields):
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


def pin(out, fields):
    recipe = dict(fields=fields, sha256=signature(fields))
    path = out / "recipe.json"
    if path.exists():
        require(bench.load(path) == recipe, "different live recipe or selection, use a new directory")
    else:
        require(not {p.name for p in out.iterdir()} - {".running", ".target-verified.json"},
                "refusing to reuse an existing bank")
        atomic_json(path, recipe)
    for sub in ("taps", "records", ".incoming"):
        (out / sub).mkdir(exist_ok=True)
    return recipe


def qa_for(row, event, meta, recipe):
    ids, out = row["prompt_ids"], row["output_ids"]
    settings = recipe["fields"]["sampling"]
    require(event["recipe"] == recipe["sha256"] and event["prompt_sha256"] == token_hash(ids)
            and event["rid"] == meta["id"] and row["finish_reason"] == meta["finish_reason"]
            and row["teacher_revision"] == LOCK["teacher"]["revision"] and row["sampling"] == settings,
            "mismatched request, recipe or teacher")
    counts = bench.check_counts(dict(input_tokens=len(ids), output_ids=out, meta=meta, params=settings), WIDTH)
    a = alignment(event["first"], event["steps"], out, settings["max_new_tokens"])
    hist = Counter(s["accepted"] for s in event["steps"])
    require(counts["verify"] == len(event["steps"]) and counts["truncated_tail"] == a["truncated_tail"]
            and hist == Counter(dict(enumerate(meta.get("spec_correct_drafts_histogram", []))))
            and event["input_sha256"] == token_hash(ids + out[:a["kept"]]), "worker and request counts disagree")
    obs = observe(row)
    return dict(id=row["id"], lang=row["lang"], scenario=row["scenario"], meta=meta,
                output_sha256=token_hash(out), output_tokens=len(out), counts=counts,
                response_lang=obs.response, stream_lang=obs.stream, signals=sorted(obs.signals),
                excluded="insufficient_adjacent_labels" if a["kept"] < 2 else None, **event, **a)


def aligned_record(rec):
    row, qa = rec["response"], rec["qa"]
    trimmed = {k: v for k, v in row.items() if k not in ("engine_text", "finish_reason")}
    return dict(trimmed, output_ids=row["output_ids"][:qa["kept"]], text=rec["aligned_text"],
                raw_finish_reason=row["finish_reason"], raw_output_sha256=qa["output_sha256"],
                unfed_tail=qa["unfed_tail"])


def validate_feature(out, rec, *, finite=False):
    qa = rec["qa"]
    if qa["excluded"]:
        return None
    row = aligned_record(rec)
    item = check_file(out / "taps", row)
    path = nonsealed(out / item["path"])
    with safe_open(path, framework="pt", device="cpu") as f:
        pos = f.get_tensor("positions")
        require(pos.dtype == torch.long and torch.equal(pos, torch.arange(item["tokens"]))
                and f.get_tensor("input_ids").dtype == torch.long
                and item["chunks"] == [item["prompt_tokens"]] + qa["chunks"], "incorrect positions or chunks")
        if finite:
            require(all(torch.isfinite(x).all() for x in f.get_tensor("hidden_states").split(512)),
                    "nonfinite committed features")
    return dict(index=item, sha256=bench.sha(path))


def ingest(out, i, recipe, src, reply, rid, tok):
    stage = out / ".incoming" / rid
    event = bench.load(stage.with_suffix(".json"))
    meta = {k: v for k, v in reply["meta_info"].items() if k in bench.META or k in bench.COUNTERS}
    ids = list(reply["output_ids"])
    row = dict(src, teacher_revision=LOCK["teacher"]["revision"], sampling=recipe["fields"]["sampling"],
               output_ids=ids, text=tok.decode(ids), engine_text=reply.get("text"), finish_reason=meta["finish_reason"])
    require(event["rid"] == rid, "different scheduler request")
    qa = qa_for(row, event, meta, recipe)
    rec = dict(response=row, qa=qa, aligned_text=tok.decode(ids[:qa["kept"]]))
    if not qa["excluded"]:
        require(MASK not in ids, "mask token in teacher continuation")
        dst = out / "taps" / (qa["input_sha256"] + ".safetensors")
        # A crash before the receipt can leave an orphan. Never adopt its tensors.
        if dst.exists():
            dst.rename(out / ".incoming" / (rid + ".orphan"))
        stage.with_suffix(".safetensors").replace(dst)
    rec["feature"] = validate_feature(out, rec, finite=True)
    atomic_json(out / "records" / f"{i:07d}.json", dict(data=rec, sha256=digest(rec)))
    stage.with_suffix(".json").unlink()
    return rec


def receipt(out, i, recipe):
    doc = bench.load(out / "records" / f"{i:07d}.json")
    rec = doc["data"]
    row, qa = rec["response"], rec["qa"]
    require(digest(rec) == doc["sha256"] and [row["id"], token_hash(row["prompt_ids"])]
            == recipe["fields"]["plan"][i], "damaged receipt or changed prompt")
    event = {k: qa[k] for k in ("rid", "recipe", "input_sha256", "prompt_sha256", "first", "steps")}
    require(qa_for(row, event, qa["meta"], recipe) == qa and validate_feature(out, rec) == rec["feature"],
            "changed feature or mismatched receipt")
    return rec


def export(out, recipe, records, *, verify=False):
    valid = [r for r in records if r["feature"]]
    require(len(records) == len(recipe["fields"]["plan"]), "incomplete capture")
    streams = {"responses": [r["response"] for r in records], "qa": [r["qa"] for r in records],
               "aligned": [aligned_record(r) for r in valid], "features": [r["feature"]["index"] for r in valid]}
    hashes = {}
    for name, data in streams.items():
        path = out / (name + ".jsonl")
        if verify:
            require(list(read_rows(path)) == data, f"changed {name} export")
        else:
            tmp = path.with_suffix(".tmp")
            with tmp.open("w", encoding="utf8") as handle:
                for row in data:
                    print(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")), file=handle)
            tmp.replace(path)
        hashes[name] = bench.sha(path)
    summary = dict(recipe=recipe["sha256"], rows=len(records), usable=len(valid), sha256=hashes,
                   output_tokens=sum(x["output_tokens"] for x in streams["qa"]),
                   assistant_tokens=sum(x["assistant_tokens"] for x in streams["features"]),
                   unfed_tail_tokens=sum(len(x["unfed_tail"]) for x in streams["qa"]),
                   discarded_after_stop=sum(x["discarded_after_stop"] for x in streams["qa"]),
                   verified_blocks=sum(len(x["steps"]) for x in streams["qa"]))
    if verify:
        require(bench.load(out / "summary.json") == summary, "changed live summary")
    else:
        atomic_json(out / "summary.json", summary)
    return summary


def verify(out):
    recipe = bench.load(out / "recipe.json")
    fields = recipe["fields"]
    require(fields["schema"] == SCHEMA and signature(fields) == recipe["sha256"]
            and fields["split"] in SPLITS and fields["teacher"] == LOCK["teacher"]["revision"]
            and fields["tap_ids"] == list(TAPS) and fields["draft"]["weights_sha256"] == bench.locked_draft("incoai")[1],
            "not a locked live bank")
    records = [receipt(out, i, recipe) for i in range(len(fields["plan"]))]
    return export(out, recipe, records, verify=True)


def capture(a):
    import sglang
    from sglang.srt.entrypoints.engine import Engine

    server_path = nonsealed(a.server)
    context = bench.load(server_path)["context_length"]
    cfg = SimpleNamespace(server=server_path, mode="incoai", context_length=context)
    server, kind, weights, config = bench.configure(cfg, None)
    require(not os.getenv("Q4_CJK_TAPS") and kind == "DFLASH" and bench.dflash_width(server) == WIDTH
            and server.get("chunked_prefill_size") == -1 and server.get("max_prefill_tokens", context) >= context
            and server["dtype"] == "bfloat16" and server["kv_cache_dtype"] == "bf16"
            and not server.get("allow_auto_truncate") and context <= 32768,
            "use the complete-prefill BF16 width-eight evaluation configuration without replay hooks")
    target = Path(server["model_path"])
    tok = tokenizer(target)
    rows = select_prompts(a, tok, context)
    sources = bench.engine_sources(sglang, require_dmtp=True, require_qsa=True)
    settings = dict(bench.params("greedy", a.max_tokens, natural=True), skip_special_tokens=False)
    fields = dict(schema=SCHEMA, split=a.split, teacher=LOCK["teacher"]["revision"],
                  draft=dict(weights_sha256=weights, config_sha256=config), tap_ids=list(TAPS),
                  draft_revision=LOCK["incoai"]["revision"], engine=server, sampling=settings,
                  hardware=bench.hardware(sources), prompts_sha256=bench.sha(nonsealed(a.prompts)),
                  plan=[[r["id"], token_hash(r["prompt_ids"])] for r in rows],
                  writers={k: bench.sha(Path(__file__).with_name(k)) for k in
                           ("live_capture.py", "block_parity.py", "bench.py", "common.py")})
    out = a.out
    recipe = pin(out, fields)
    records = {}
    for i in range(len(rows)):
        if (out / "records" / f"{i:07d}.json").exists():
            records[i] = receipt(out, i, recipe)
    if len(records) < len(rows):
        bench.check_target(target, out)

        class LiveEngine(Engine):
            run_scheduler_process_func = staticmethod(partial(
                live_scheduler, str(out / ".incoming"), a.max_tokens, recipe["sha256"]))

        engine = LiveEngine(**server)
        try:
            resolved, width = bench.inspect_engine(engine, server, kind)
            require(width == WIDTH and resolved["chunked_prefill_size"] == -1, "changed live protocol")
            witness = out / "resolved.json"
            if witness.exists():
                require(bench.load(witness) == resolved, "changed runtime on resume")
            else:
                atomic_json(witness, resolved)
            for i, src in enumerate(rows):
                if i in records:
                    continue
                rid = uuid.uuid4().hex
                with bench.deadline(a.timeout):
                    reply = engine.generate(input_ids=list(src["prompt_ids"]), sampling_params=dict(settings), rid=rid)
                rec = ingest(out, i, recipe, src, reply, rid, tok)
                records[i] = rec
                qa = rec["qa"]
                print(json.dumps(dict(id=qa["id"], completed=len(records), total=len(rows),
                                      raw=qa["output_tokens"], kept=qa["kept"], verify=qa["counts"]["verify"],
                                      excluded=qa["excluded"])), flush=True)
        finally:
            engine.shutdown()
    return export(out, recipe, [records[i] for i in range(len(rows))])


def compare_trace(index, trace, expected, draft, live):
    """Compare match masks only where the live selector actually ran."""
    traced = bench.load(nonsealed(trace))
    shared = traced["shared"]
    require(traced["draft"] == draft and shared["index_sha256"] == bench.sha(nonsealed(index))
            and traced["rows_sha256"] == digest(traced["rows"]), "wrong draft, index or trace digest")
    items = list(read_rows(index))
    ids = [(r["id"], r["input_sha256"], r["assistant_tokens"], r["lang"], r["scenario"]) for r in items]
    require(digest(ids) == shared["validation_sha256"] and ids == expected and ids,
            "trace must use the same ordered, aligned ID streams")
    rows = []
    for item, row in zip(items, traced["rows"], strict=True):
        qa, output = live[item["id"]]
        n = qa["kept"]
        require(row["tokens"] == n and row["prompt_tokens"] == item["prompt_tokens"]
                and all(row[k] == item[k] for k in ("id", "lang", "scenario")), "unpaired trace row")
        offline = evaluate_trace(row, n)
        masks = bytes.fromhex(row["masks"])
        anchors = mismatch = slots = diff = 0
        first = None
        for step in qa["steps"]:
            pos = step["offset"]
            if pos >= n-1:
                continue
            size = min(WIDTH-1, n-1-pos)
            actual = sum(int(t == output[pos+j]) << (j-1) for j, t in enumerate(step["path"][1:size+1], 1))
            other = masks[3*pos] & ((1 << size)-1)
            slots += size
            anchors += 1
            diff += (actual ^ other).bit_count()
            # Later slots are evaluated against the true continuation even after a miss.
            hits = lambda bits: next((j for j in range(size) if not bits & (1 << j)), size)
            require(hits(actual) == min(step["accepted"], size), "observed accept length disagrees with labels")
            if hits(actual) != hits(other):
                mismatch += 1
                if first is None:
                    first = pos
        rows.append(dict(id=item["id"], lang=item["lang"], scenario=item["scenario"], tokens=n,
                         live_verifies=anchors, offline_verifies=offline["verifies"], first_different_anchor=first,
                         different_accept_lengths=mismatch, compared_slots=slots, different_match_bits=diff))
    totals = {k: sum(r[k] for r in rows) for k in ("tokens", "live_verifies", "offline_verifies",
              "different_accept_lengths", "compared_slots", "different_match_bits")}
    return dict(rows=rows, totals=totals, live_al_on_aligned_prefix=totals["tokens"]/totals["live_verifies"],
                offline_al_proxy=totals["tokens"]/totals["offline_verifies"], shared=shared)


def compare(a):
    verify(a.out)
    fields = bench.load(a.out / "recipe.json")["fields"]
    index = a.out / "features.jsonl"
    expected = [(r["id"], r["input_sha256"], r["assistant_tokens"], r["lang"], r["scenario"])
                for r in read_rows(index)]
    live = {q["id"]: (q, r["output_ids"]) for q, r in zip(
        read_rows(a.out / "qa.jsonl"), read_rows(a.out / "responses.jsonl"), strict=True)}
    report = {"live_features": compare_trace(index, a.trace, expected, fields["draft"], live)}
    if a.replay_index:
        replay = nonsealed(a.replay_index)
        require(replay != index and all(r["recipe"] != signature(fields) for r in read_rows(replay)),
                "the replay bank must be independent")
        report["replayed_features"] = compare_trace(replay, a.replay_trace, expected, fields["draft"], live)
        for key in ("chunk", "bindings_sha256", "script_sha256", "backend", "draft_schema_sha256", "torch", "device"):
            require(report["live_features"]["shared"][key] == report["replayed_features"]["shared"][key],
                    f"offline trace configuration changed: {key}")
    dest = nonsealed(a.report) if a.report else a.out / "comparison.json"
    atomic_json(dest, report)
    return {key: {k: v for k, v in obj.items() if k not in ("rows", "shared")} for key, obj in report.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    run, check, cmp = (sub.add_parser(name) for name in ("capture", "verify", "compare"))
    for p in (run, check, cmp):
        p.add_argument("--out", required=True, type=Path)
    run.add_argument("--server", required=True, type=Path)
    run.add_argument("--prompts", required=True, type=Path)
    run.add_argument("--split", required=True, choices=SPLITS)
    run.add_argument("--data", type=Path, default=ROOT / "data")
    run.add_argument("--ids", help="Comma-separated IDs or @path containing one ID per line")
    run.add_argument("--limit", type=int)
    run.add_argument("--max-tokens", type=int, default=192)
    run.add_argument("--timeout", type=int, default=240)
    cmp.add_argument("--trace", required=True, type=Path)
    cmp.add_argument("--replay-index", type=Path)
    cmp.add_argument("--replay-trace", type=Path)
    cmp.add_argument("--report", type=Path)
    a = parser.parse_args(argv)
    a.out = nonsealed(a.out)
    if a.action == "capture":
        if min(a.max_tokens, a.timeout, 1 if a.limit is None else a.limit) < 1:
            parser.error("positive limit, token budget and timeout required")
        a.out.mkdir(mode=0o700, parents=True, exist_ok=True)
        with (a.out / ".running").open("a") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            result = capture(a)
    elif a.action == "verify":
        result = verify(a.out)
    else:
        if bool(a.replay_index) != bool(a.replay_trace):
            parser.error("supply --replay-index and --replay-trace together")
        result = compare(a)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
