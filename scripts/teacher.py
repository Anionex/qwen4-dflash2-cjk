"""Generate unedited teacher continuations, then replay complete sequences to disk."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import torch
from safetensors import safe_open
from safetensors.torch import save_file, load_file

from common import LOCK, MASK, TAPS, atomic_json, prompt_ids, read_rows, token_hash, tokenizer

BINDING_SHAPE = (248320, 2048)


def pin_recipe(out, params, *, soft_bindings=None):
    # Include every relevant numerical and replay setting, even for resumed work.
    source = Path(os.environ.get("SGLANG_SRC","src/sglang"))/"python/sglang/srt/models/qwen4_exp.py"
    source_sha = (hashlib.sha256(source.read_bytes()).hexdigest() if source.is_file()
                  else "unavailable")
    fields = dict(teacher=LOCK["teacher"]["revision"], engine=params,
                  tap_ids=TAPS, signal="HC attention inputs at tap_id + 1",
                  position_origin=0, precision="NVFP4 experts / FP8 PLE / BF16 taps",
                  writer=hashlib.sha256(Path(__file__).with_name("tap_writer.py").read_bytes()).hexdigest(),
                  sglang="3d4f0658d19e0db14c20b03f120ba74be814f361",
                  capture_patch=source_sha, torch=str(torch.__version__))
    if params.get("moe_runner_backend") == "marlin":
        from patch_marlin import RELATIVE, stamp
        fields.update(expert_kernel=stamp(source.parents[1]/RELATIVE),
                      precision="NVFP4 experts with BF16 activations / FP8 PLE / BF16 taps")
    if soft_bindings is not None:
        from soft_taps import recipe_fields
        if params["chunked_prefill_size"] != -1:
            raise ValueError("soft targets require an unchunked replay")
        fields["soft_targets"] = recipe_fields(soft_bindings)
    key = hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()
    manifest = out/"recipe.json"
    if manifest.exists() and json.loads(manifest.read_text())["sha256"] != key:
        raise ValueError("different teacher, prefill, layer or numerical settings in output directory")
    atomic_json(manifest, dict(sha256=key, fields=fields))
    return key


def batches(items, n, max_tokens=16384, reserve=0):
    """Bound live KV demand including the maximum response of each active request."""
    group, total = [], 0
    for item in items:
        size = len(item["prompt_ids"]) + len(item.get("output_ids", [])) + reserve
        if group and (len(group) == n or total + size > max_tokens):
            yield group
            group, total = [], 0
        group.append(item)
        total += size
    if group:
        yield group


def append_jsonl(path, rows):
    with path.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def compact(rows):
    return {k: sum(len(r["output_ids"]) for r in rows if r["lang"] == k)
            for k in ("zh", "ja", "ko", "en", "code")}


def extract_bindings(model_path, dest, *, reuse=False):
    index = json.loads((model_path/"model.safetensors.index.json").read_text())["weight_map"]
    weights = {}
    for alias, name in [("embed_tokens", "model.language_model.embed_tokens.weight"),
                        ("lm_head", "lm_head.weight")]:
        with safe_open(model_path/index[name], framework="pt", device="cpu") as f:
            t = f.get_tensor(name)
        if t.shape != BINDING_SHAPE or t.dtype != torch.bfloat16:
            raise RuntimeError(f"wrong frozen table {name}")
        weights[alias] = t
    if not (reuse and dest.exists()):
        tmp = dest.with_suffix(".tmp")
        save_file(weights, tmp, metadata={"revision": LOCK["teacher"]["revision"]})
        tmp.replace(dest)
    with safe_open(dest, framework="pt", device="cpu") as f:
        if reuse and ((f.metadata() or {}).get("revision") != LOCK["teacher"]["revision"]
                      or set(f.keys()) != set(weights)):
            raise RuntimeError("wrong frozen binding revision or tensor keys")
        for key, value in weights.items():
            if f.get_tensor(key).dtype != value.dtype or not torch.equal(
                    f.get_tensor(key).view(torch.int16), value.view(torch.int16)):
                raise RuntimeError("frozen table copy failed")


def output_objects(reply, n):
    if isinstance(reply, dict):
        reply = [reply]
    if len(reply) != n:
        raise RuntimeError(f"expected {n} results, got {len(reply)}")
    for o in reply:
        meta = o["meta_info"]
        if meta.get("finish_reason", {}).get("type") not in ("length", "stop"):
            raise RuntimeError(f"aborted teacher request: {meta.get('finish_reason')}")
        if len(o["output_ids"]) != meta["completion_tokens"]:
            raise RuntimeError("different ID and completion counts")
    return reply


def run_generate(engine, tok, rows, path, args):
    # No regenerated text is concatenated to a prompt and re-tokenized.
    sampling = ({"temperature": 0.0, "top_k": 1, "top_p": 1.0} if args.greedy
                else {"temperature": 1.0, "top_k": 20, "top_p": 0.95})
    sampling.update(max_new_tokens=args.max_tokens, min_new_tokens=2,
                    skip_special_tokens=False, no_stop_trim=True)
    prior = {r["id"]: r for r in read_rows(path)} if path.exists() else {}
    pending = []
    for row in rows:
        if row["id"] in prior:
            r = prior[row["id"]]
            if r["prompt_ids"] != row["prompt_ids"] or r["sampling"] != sampling or r["teacher_revision"] != LOCK["teacher"]["revision"]:
                raise ValueError("resume would mix generation settings")
        else:
            pending.append(row)
    start, count = time.monotonic(), 0
    for group in batches(pending, args.batch, args.batch_tokens, reserve=args.max_tokens):
        result = output_objects(engine.generate(input_ids=[r["prompt_ids"] for r in group],
                                                sampling_params=sampling), len(group))
        records = []
        for row, o in zip(group, result):
            ids, meta = o["output_ids"], o["meta_info"]
            if meta["prompt_tokens"] != len(row["prompt_ids"]) or not ids:
                raise RuntimeError("incomplete generation")
            rec = {**row, "teacher_revision": LOCK["teacher"]["revision"], "sampling": sampling,
                   "output_ids": ids, "text": tok.decode(ids), "engine_text": o.get("text"),
                   "finish_reason": meta["finish_reason"]}
            records.append(rec)
            count += len(ids)
        append_jsonl(path, records)
        prior.update((r["id"], r) for r in records)
        print(json.dumps(dict(stage="generated", rows=len(prior), new_tokens=count,
                              tps=round(count/(time.monotonic()-start), 2))), flush=True)
    return [prior[r["id"]] for r in rows]


def check_file(root, row):
    ids = row["prompt_ids"] + row["output_ids"]
    cut = len(row["prompt_ids"])
    key = token_hash(ids)
    path = root/f"{key}.safetensors"
    with safe_open(path, framework="pt", device="cpu") as f:
        meta = f.metadata()
        x = f.get_slice("hidden_states")
        chunks = json.loads(meta["chunks"])
        manifest = json.loads((root.parent/"recipe.json").read_text())
        recipe = manifest["sha256"]
        if (meta["input_sha256"] != key or json.loads(meta["tap_ids"]) != list(TAPS)
                or meta["teacher"] != LOCK["teacher"]["revision"] or meta["recipe"] != recipe
                or meta["positions"] != "0..length-1" or int(meta["prompt_length"]) != cut
                or not chunks or min(chunks) < 1 or sum(chunks) != len(ids)
                or json.loads(meta["layer_inputs"]) != [i+1 for i in TAPS]
                or f.get_tensor("input_ids").tolist() != ids
                or f.get_tensor("loss_mask").tolist() != [0]*cut+[1]*(len(ids)-cut)
                or x.get_shape() != [len(ids), 10240] or x.get_dtype() != "BF16"):
            raise RuntimeError(f"bad tap alignment for {row['id']}")
    record = {k: row[k] for k in ("id", "lang", "scenario")} | {
        "path": f"{root.name}/{path.name}", "tokens": len(ids),
        "assistant_tokens": len(ids)-cut, "input_sha256": key, "recipe":recipe,
        "prompt_tokens":cut, "chunks":chunks}
    if manifest.get("fields", {}).get("soft_targets"):
        from soft_taps import check_head
        if chunks != [len(ids)]:
            raise RuntimeError("soft targets cannot use chunked taps")
        record.update(check_head(root, key, cut, len(ids), recipe))
        record["bindings_sha256"] = manifest["fields"]["soft_targets"]["bindings_sha256"]
    return record


def replay(engine, group, root, *, compare_api=False, projection=None):
    sequences = [r["prompt_ids"] + r["output_ids"] for r in group]
    recipe = json.loads((root.parent/"recipe.json").read_text())
    chunk = recipe["fields"]["engine"]["chunked_prefill_size"]
    plan = {token_hash(seq):dict(cut=len(row["prompt_ids"]), recipe=recipe["sha256"],
                                length=len(seq), chunk_size=chunk, ids=seq if chunk>0 else [])
            for row, seq in zip(group, sequences)}
    if len(plan) != len(group):
        raise ValueError("duplicate replay")
    if projection is not None:
        if len(plan) != 1 or not compare_api or not recipe["fields"].get("soft_targets"):
            raise ValueError("projection check needs a single soft-target canary")
        next(iter(plan.values()))["projection"] = projection
    active = root/"active.json"
    atomic_json(active, plan)
    try:
        result = engine.generate(input_ids=sequences, sampling_params={
            "temperature": 0.0, "top_k": 1, "max_new_tokens": 1},
            return_hidden_states=compare_api)
        replies = output_objects(result, len(group))
    finally:
        active.unlink(missing_ok=True)
    for seq, obj in zip(sequences, replies):
        if obj["meta_info"]["prompt_tokens"] != len(seq):
            raise RuntimeError("SGLang changed replay length")
    checked = [check_file(root, row) for row in group]
    if compare_api:
        actual = load_file(root.parent / checked[0]["path"])["hidden_states"]
        public = torch.as_tensor(replies[0]["meta_info"]["hidden_states"], dtype=torch.bfloat16).reshape(-1,10240)
        if not torch.equal(public.view(torch.int16), actual.view(torch.int16)):
            raise RuntimeError("tap writer disagrees with SGLang public auxiliary output")
        return actual, replies[0]["output_ids"][0]
    return checked


def probe(engine, tok, root, out, *, soft_bindings=None):
    # One short, separate canary checks the public API and causal prefix stability.
    pre = prompt_ids(tok, "请把数字 25 写成汉字。")
    cont = tok.encode("二十五。", add_special_tokens=False)
    row = dict(id="canary", lang="zh", scenario="alignment", prompt_ids=pre, output_ids=cont)
    if soft_bindings is None:
        short, first = replay(engine, [row], root, compare_api=True)
    else:
        import tempfile
        with tempfile.TemporaryDirectory(dir=root, prefix=".probe-") as temp:
            dest = Path(temp)/"projection.json"
            request = dict(bindings=str(soft_bindings.resolve()), report=str(dest.resolve()))
            short, first = replay(engine, [row], root, compare_api=True, projection=request)
            proof = json.loads(dest.read_bytes())
            if (proof["input_sha256"] != token_hash(pre+cont) or proof["assistant"]["rows"] != len(cont)
                    or proof["actual_next_token"]["argmax_ids"] != [first]):
                raise RuntimeError("wrong soft-target canary sequence or next token")
    more = tok.encode("再写一遍。", add_special_tokens=False)
    long, _ = replay(engine, [row | {"output_ids": cont+more}], root, compare_api=True)
    pairs = zip(short.float().chunk(5, dim=1), long[:len(short)].float().chunk(5, dim=1))
    cos = [float(torch.nn.functional.cosine_similarity(x,y,dim=-1).mean()) for x,y in pairs]
    if min(cos) < 0.97 or not torch.isfinite(short).all() or any(not t.any() for t in short.chunk(5,dim=1)):
        raise RuntimeError(f"invalid prefix consistency: {cos}")
    report = dict(public_api_bitwise_equal=True, layer_ids=TAPS, capture_inputs=[i+1 for i in TAPS],
                  mask_id=MASK, token_ids=pre+cont, next_greedy_id=first,
                  prefix_cosines=cos, shape=list(short.shape), dtype=str(short.dtype))
    if soft_bindings is not None:
        report["teacher_projection"] = proof
    atomic_json(out/"capture_alignment.json", report)
    print(json.dumps(report), flush=True)


def run_capture(engine, rows, root, out, batch):
    done, pending = {}, []
    fields = json.loads((out/"recipe.json").read_text())["fields"]
    retry = ()
    if fields.get("soft_targets"):
        from soft_taps import IncompleteHead
        retry = (IncompleteHead,)
    if fields["engine"]["chunked_prefill_size"] > 0:
        batch = 1
    for row in rows:
        if len(row["output_ids"]) < 2 or MASK in row["output_ids"]:
            raise ValueError(f"invalid continuation for {row['id']}")
        key = token_hash(row["prompt_ids"]+row["output_ids"])
        if (root/f"{key}.safetensors").exists():
            try:
                done[row["id"]] = check_file(root,row)
            except retry:
                pending.append(row)
        else:
            pending.append(row)
    start, tokens = time.monotonic(), 0
    for group in batches(pending, batch, max_tokens=8192):
        before = time.monotonic()
        for r in replay(engine, group, root):
            done[r["id"]] = r
            tokens += r["tokens"]
        print(json.dumps(dict(stage="features", rows=len(done), new_tokens=tokens,
                              batch_seconds=round(time.monotonic()-before, 6),
                              tps=round(tokens/(time.monotonic()-start), 2))), flush=True)
    tmp = out/".features.tmp"
    tmp.write_text("".join(json.dumps(done[r["id"]], ensure_ascii=False)+"\n" for r in rows))
    tmp.replace(out/"features.jsonl")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", type=Path, required=True)
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stage", choices=["smoke","generate","capture","both"], required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--batch-tokens", type=int, default=16384,
                    help="Generation KV budget including response caps. A longer request runs alone.")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--bindings", type=Path)
    ap.add_argument("--soft-targets", action="store_true",
                    help="Also save terminal HC head inputs on the dedicated full-prefix capture tree")
    ap.add_argument("--validation", type=Path, help="Separate greedy validation prompts in a generation job")
    ap.add_argument("--validation-tokens", type=int, default=192)
    args = ap.parse_args()
    params = json.loads(args.server.read_text())
    soft_bindings = None
    if args.soft_targets:
        if args.stage != "capture" or params.get("chunked_prefill_size", -1) != -1:
            ap.error("--soft-targets requires --stage capture and unchunked prefill")
        soft_bindings = args.bindings or Path("work/bindings.safetensors")
        if args.bindings is None and not soft_bindings.is_file():
            ap.error("supply --bindings to create a new frozen table file")
    if not 0 < args.batch_tokens <= params["max_total_tokens"]:
        ap.error("generation batch budget must fit the server KV pool")
    model = Path(params["model_path"]).resolve()
    tok = tokenizer(model)
    capture = args.stage != "generate"
    rows = list(read_rows(args.prompts))[:args.limit]
    if args.stage == "smoke" and len(rows) != 16:
        raise ValueError("smoke needs 16 training samples")
    if not rows or len({r["id"] for r in rows}) != len(rows) or args.batch < 1:
        raise ValueError("empty, duplicate, or invalid batch")
    val = list(read_rows(args.validation)) if args.validation else []
    if args.validation and (not val or args.stage != "generate" or
                            len({r["id"] for r in rows+val})!=len(rows)+len(val)):
        raise ValueError("validation must be separate, nonempty and reserved for generation")
    if not params["disable_radix_cache"] or params.get("speculative_draft_model_path"):
        raise ValueError("teacher must be uncached and draft free")
    if params["dtype"] != "bfloat16" or params["tp_size"] != 1 or params["kv_cache_dtype"] != "bf16":
        raise ValueError("this capture recipe requires TP=1 and BF16 activations/KV")
    for r in val:
        r["prompt_ids"] = prompt_ids(tok,r["prompt"])
        if len(r["prompt_ids"])+args.validation_tokens+6 > params["context_length"]:
            raise ValueError("validation context overflow")
    for r in rows:
        ids = prompt_ids(tok, r["prompt"])
        if args.stage == "capture" and (ids != r["prompt_ids"] or r["teacher_revision"] != LOCK["teacher"]["revision"]):
            raise ValueError("teacher or exact tokenization drift")
        r["prompt_ids"] = ids
        new = len(r["output_ids"]) if args.stage == "capture" else args.max_tokens
        if len(ids)+new+6 > params["context_length"]:
            raise ValueError(f"context overflow: {r['id']}")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    root = (out/"taps").resolve()
    if capture:
        root.mkdir(exist_ok=True)
        (root/"active.json").unlink(missing_ok=True)
        os.environ["Q4_CJK_TAPS"] = str(root)
        params.setdefault("chunked_prefill_size",-1)
        params.update(enable_return_aux_hidden_states=True, enable_return_hidden_states=True,
                      speculative_algorithm="DFLASH", return_aux_hidden_state_layer_ids=list(TAPS),
                      return_hidden_states_mode="full", disable_prefill_cuda_graph=True)
    else:
        os.environ.pop("Q4_CJK_TAPS", None)
    if soft_bindings is not None:
        soft_bindings.parent.mkdir(exist_ok=True, parents=True)
        extract_bindings(model, soft_bindings, reuse=True)
    pin_recipe(out, params, soft_bindings=soft_bindings)
    if args.bindings and not args.soft_targets:
        args.bindings.parent.mkdir(exist_ok=True, parents=True)
        extract_bindings(model, args.bindings)
    atomic_json(out/"engine.json", params)
    from runtime_check import verify_engine
    verify_engine(soft_targets=args.soft_targets)
    import sglang as sgl
    start = time.monotonic()
    engine = sgl.Engine(**params)
    durations = {"startup": time.monotonic()-start}
    try:
        if capture:
            start = time.monotonic()
            probe(engine, tok, root, out, soft_bindings=soft_bindings)
            durations["canary"] = time.monotonic()-start
        if args.stage != "capture":
            if val:
                va = argparse.Namespace(**vars(args))
                va.greedy, va.max_tokens = True, args.validation_tokens
                start = time.monotonic()
                val = run_generate(engine,tok,val,out/"validation.jsonl",va)
                durations["validation"] = time.monotonic()-start
            start = time.monotonic()
            rows = run_generate(engine,tok,rows,out/"raw.jsonl",args)
            durations["generate"] = time.monotonic()-start
        if capture:
            start = time.monotonic()
            run_capture(engine,rows,root,out,args.batch)
            durations["capture"] = time.monotonic()-start
        report = {"rows":len(rows), "output_tokens":compact(rows), "stage":args.stage,
                  "max_batch_rows":args.batch, "generation_batch_tokens":args.batch_tokens,
                  "validation_rows":len(val),"validation_tokens":compact(val),
                  "prompt_tokens":sum(len(r["prompt_ids"]) for r in rows),
                  "seconds":durations,
                  "teacher_revision":LOCK["teacher"]["revision"]}
        atomic_json(out/"summary.json",report)
        print(json.dumps(report),flush=True)
    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()
