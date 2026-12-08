"""One synthetic request, two real DFlash2 blocks, then offline SpecForge replay.

See scripts/block_parity.md. The scheduler hooks exist only in this process tree.
Raw traces contain token IDs and target states. Share only report.json.
"""
import argparse
from contextlib import ExitStack
from functools import partial
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from common import LOCK, MASK, TAPS, atomic_json, prompt_ids, token_hash, tokenizer


WIDTH = 8
SLOTS = WIDTH - 1
WINDOW_LEFT = 2047
CASES = ("first", "after_partial")
PROMPT = "用一段自然的中文描写深夜车站突然停电、几位陌生人相互帮助的场景。请写出具体的动作和对话。"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def cpu(t):
    # The next graph replay and worker buffer writes reuse the same storage.
    return t.detach().to(device="cpu", copy=True).contiguous()


def case_for(commits):
    if not commits:
        return CASES[0]
    # commit_lens includes the anchor. Require both a hit and a miss.
    return CASES[1] if 1 < commits[-1] < WIDTH else None


class Trace:
    """TP1, one uncached request. Preserve only target rows actually committed."""

    def __init__(self, root, end=None):
        self.root = Path(root)
        self.end = end
        self.chunks, self.commits, self.accepted = [], [], []
        self.pending = None
        self.length = 0
        self.done = False

    def append(self, args, n):
        positions = cpu(args["positions"].reshape(-1)[:n]).long()
        require(n > 0 and torch.equal(positions, torch.arange(self.length, self.length+n, device="cpu")),
                "target positions are not a contiguous, uncached prefix")
        hidden = args["target_hidden"]
        require(hidden.ndim == 2 and hidden.shape[0] >= n and hidden.dtype == torch.bfloat16
                and not args.get("projected", False), "expected raw BF16 target taps")
        chunk = dict(features=cpu(hidden[:n]), positions=positions)
        for key in ("cache_loc", "swa_cache_loc"):
            if args.get(key) is not None:
                chunk[key] = cpu(args[key].reshape(-1)[:n]).long()
        self.chunks.append(chunk)
        self.length += n

    def cat(self, key):
        return torch.cat([row[key] for row in self.chunks])

    def read_cache(self, worker, block):
        """Read physical committed-prefix rows after the worker's _join_aux()."""
        router = worker.draft_model_runner.token_to_kv_pool.layer_router
        layers = worker.draft_model.layers
        for tag, layer in (("first", layers[0]), ("last", layers[-1])):
            route = router.layer(layer.self_attn.attn.layer_id)
            key = "cache_loc" if route.owner else "swa_cache_loc"
            locations = self.cat(key)[-WINDOW_LEFT:]
            require(locations.numel() == min(self.length, WINDOW_LEFT)
                    and locations.unique().numel() == locations.numel(),
                    "visible draft cache locations missing or aliased")
            for name, values in zip(("k", "v"), route.kv(), strict=True):
                require(values.dtype == torch.bfloat16 and values.ndim == 3
                        and 0 <= locations.min() and locations.max() < len(values),
                        "expected dense BF16 draft KV rows at physical locations")
                block[f"{tag}_{name}"] = cpu(values.index_select(0, locations.to(values.device)))

    def before(self, worker, batch):
        if self.end is not None and self.length >= self.end:
            # The overlap scheduler can launch an extra block beyond the output cap.
            self.done = True
            return
        require(batch.batch_size == 1 and self.length > 0 and self.pending is None,
                "expected one initialized draft request")
        require(torch.equal(cpu(batch.positions).reshape(-1).long(),
                            torch.arange(self.length, self.length+WIDTH, device="cpu")), "draft position shift")
        if not case_for(self.commits):
            return
        self.pending = dict(ids=cpu(batch.input_ids).flatten().long(),
                            positions=cpu(batch.positions).flatten().long(),
                            embeds=cpu(batch.input_embeds))
        self.read_cache(worker, self.pending)

    def after(self, worker, result):
        if self.pending is None:
            return
        self.pending["hidden"] = cpu(result.logits_output.hidden_states)
        self.pending["graph"] = torch.tensor(bool(result.can_run_graph), device="cpu")
        sampler = worker._draft_sampler
        if sampler is not None and result.can_run_graph:
            self.pending["candidates"] = cpu(sampler.candidate_out[0]).long()

    def commit(self, worker, args):
        n = int(args["commit_lens"].item())
        require(1 <= n <= WIDTH, "bad verify commit length")
        tokens = cpu(worker._draft_block_tokens_buf[0]).long()
        require(tokens.shape == (WIDTH,), "unexpected proposal shape")
        case = case_for(self.commits)
        if case:
            block = self.pending
            require(block is not None and "candidates" in block, "missing real selector output")
            require(block["ids"][0] == tokens[0], "proposal anchor changed")
            block.update(proposed=tokens[1:], commits=torch.tensor(self.commits, dtype=torch.long, device="cpu"),
                         committed_ids=torch.tensor(self.accepted, dtype=torch.long, device="cpu"),
                         target_positions=self.cat("positions"), features=self.cat("features"))
            tmp = self.root / f".{case}.tmp"
            save_file(block, tmp)
            tmp.replace(self.root / f"{case}.safetensors")
            self.pending = None
            if case == CASES[1]:
                self.done = True
                return
        self.commits.append(n)
        self.accepted.extend(tokens[:n].tolist())
        self.append(args, n)


def install(worker, trace):
    """Wrap already initialized instances. No hook runs during graph capture."""
    require(worker.block_size == WIDTH and worker.selector is not None
            and not worker.draft_model.shift_label and worker._fused_select is None,
            "requires stock TP1 DFlash2, unshifted selector and width 8")
    runner = worker.draft_model_runner
    prefill = worker._append_target_hidden_to_draft_kv_by_loc
    decode = worker._append_target_hidden_decode
    forward = runner.forward
    lattice = worker.selector.build_lattice

    def on_prefill(**kw):
        # The decode implementation can also call this method under an aux graph.
        if not trace.done and kw.get("commit_lens") is None:
            require(not trace.commits, "unexpected second prompt")
            trace.append(kw, int(kw["extend_lens"].item()))
        return prefill(**kw)

    def on_forward(forward_batch, *args, **kw):
        if trace.done:
            return forward(forward_batch, *args, **kw)
        trace.before(worker, forward_batch)
        result = forward(forward_batch, *args, **kw)
        trace.after(worker, result)
        return result

    def on_lattice(**kw):
        scores = lattice(**kw)
        if trace.pending is not None:
            # Only the eager sampler exposes these internal tensors to Python.
            trace.pending.update(candidates=cpu(kw["candidate_ids"][0]).long(),
                                 unary=cpu(kw["unary_logits"][0]), lattice=cpu(scores[0]))
        return scores

    def on_decode(**kw):
        if not trace.done:
            trace.commit(worker, kw)
        return decode(**kw)

    worker._append_target_hidden_to_draft_kv_by_loc = on_prefill
    worker._append_target_hidden_decode = on_decode
    runner.forward = on_forward
    worker.selector.build_lattice = on_lattice


def diagnostic_scheduler(root, end, *args, **kw):
    # Engine explicitly supports replacing the scheduler subprocess entry point.
    from sglang.srt.managers import scheduler
    loop = scheduler.Scheduler.run_event_loop

    def instrumented(instance):
        install(instance.draft_worker, Trace(root, end))
        return loop(instance)

    scheduler.Scheduler.run_event_loop = instrumented
    return scheduler.run_scheduler_process(*args, **kw)


def summarize_error(a, b):
    require(a.shape == b.shape and a.numel() and torch.isfinite(a).all()
            and torch.isfinite(b).all(), "non-finite or misaligned activations")
    x, y = a.float(), b.float()
    diff = x - y
    return dict(shape=list(x.shape), changed=int((diff != 0).sum()),
                max_abs=float(diff.abs().max()), rmse=float(diff.square().mean().sqrt()),
                cosine=float(torch.nn.functional.cosine_similarity(x.flatten(), y.flatten(), dim=0)))


def path_diff(a, b):
    require(a.shape == b.shape == (SLOTS,), "bad selector path")
    hits = (a == b).long()
    return dict(equal_slots=int(hits.sum()), equal_prefix=int(hits.cumprod(0).sum()),
                mismatch_slots_1_based=((hits == 0).nonzero().flatten() + 1).tolist())


def head_comparison(model, hidden, b, anchor, *, isolate=False):
    """Separate the head and top-k tie behavior from backbone drift."""
    selector = model.candidate_selector
    logits = model.compute_logits(hidden[None, 1:])
    k = selector.top_k
    values, ids = logits.topk(k, dim=-1)
    cutoff = logits.topk(k+1, dim=-1).values
    observed = b["candidates"][None]
    require(observed.shape == ids.shape and not (observed.sort(-1).values.diff(dim=-1) == 0).any(),
            "invalid candidate set")
    same_set = (ids.sort(-1).values == observed.sort(-1).values).all(-1)
    ties = cutoff[..., k-1] == cutoff[..., k]
    common = dict(hidden_states=hidden[None, 1:], anchor_token_ids=anchor)
    selected = selector.greedy_path(candidate_ids=ids, unary_logits=values, **common)[0]
    result = dict(path=path_diff(selected, b["proposed"]), equal_sets=int(same_set.sum()),
                  equal_order=int((ids == observed).all(-1).sum()), cutoff_ties=int(ties.sum()),
                  differing_sets_on_tied_slots=int((~same_set & ties).sum()))
    if isolate:
        gathered = logits.gather(-1, observed)
        actual = b["unary"][None] if "unary" in b else gathered
        forced = dict(candidate_ids=observed, unary_logits=actual, **common)
        path = selector.greedy_path(**forced)[0]
        result["fixed_candidates_path"] = path_diff(path, b["proposed"])
        result["fixed_unary_source"] = "observed" if "unary" in b else "specforge_reprojection"
        if "unary" in b:
            result["unary"] = summarize_error(gathered[0], b["unary"])
            result["lattice"] = summarize_error(selector.build_lattice(**forced)[0], b["lattice"])
    return result


def trace_kv(stack, module, label, result, anchor, n):
    """Ask the official GQA implementation to return its unmodified post-RoPE KV."""
    def request(_module, args, kw):
        return args, dict(kw, output_kv=True)

    def receive(_module, _args, output):
        hidden, kv = output
        for suffix, tensor in (("k", kv.key), ("v", kv.value)):
            result[f"{label}_{suffix}"] = tensor[0, :, anchor-n:anchor].transpose(0, 1)
        return hidden

    stack.callback(module.register_forward_pre_hook(request, with_kwargs=True).remove)
    stack.callback(module.register_forward_hook(receive).remove)


@torch.no_grad()
def replay_block(model, b, sequence, prompt_len, case):
    from specforge.algorithms.objectives.inputs import prepare_blocks
    config = model.config.draft
    anchor = len(b["features"])
    commits = b["commits"].tolist()
    require(case == case_for(commits) and all(1 <= n <= WIDTH for n in commits)
            and not any(1 < n < WIDTH for n in commits[:-1]), "wrong block selected")
    require(prompt_len + sum(commits) == anchor < len(sequence)
            and torch.equal(b["committed_ids"], sequence[prompt_len:anchor])
            and torch.equal(b["target_positions"], torch.arange(anchor, device=sequence.device)),
            "committed prefix disagrees with the visible request")
    require(b["features"].dtype == b["hidden"].dtype == b["embeds"].dtype == torch.bfloat16
            and b["hidden"].shape == b["embeds"].shape == (WIDTH, config.hidden_size)
            and torch.isfinite(b["features"]).all(), "unexpected BF16 activations")
    # Same input protocol as validation.py. Future target rows have no visibility.
    ids = sequence[:anchor+WIDTH][None]
    positions = torch.arange(ids.shape[1], device=ids.device)[None]
    states = torch.nn.functional.pad(b["features"], (0, 0, 0, ids.shape[1]-anchor))[None]
    batch = dict(input_ids=ids, loss_mask=(positions >= prompt_len).long(), hidden_states=states,
                 attention_mask=torch.ones_like(ids, dtype=torch.bool),
                 anchors=ids.new_tensor([[anchor]]), anchor_keep=ids.new_ones((1, 1), dtype=torch.bool))
    blocks = prepare_blocks(config, batch)
    layout = blocks.layer_inputs[0].attention_layout
    require(torch.equal(blocks.input_ids[0], b["ids"]) and torch.equal(layout.query_positions[0], b["positions"])
            and int(layout.context_blocks.context_lengths.item()) == anchor, "anchor, masks or positions differ")
    require((b["proposed"][:, None] == b["candidates"]).any(-1).all(),
            "proposal outside observed candidate set")
    require(("unary" in b) == ("lattice" in b) and ("lattice" in b or bool(b["graph"])),
            "incomplete selector trace")
    observations = {}
    layers = model.backbone.layers
    with ExitStack() as stack:
        for label, layer in (("first", layers[0]), ("last", layers[-1])):
            n = len(b[f"{label}_k"])
            require(n == min(anchor, WINDOW_LEFT), "incomplete visible KV rows")
            trace_kv(stack, layer.self_attn, label, observations, anchor, n)
        hidden = model(blocks.input_ids, states, blocks.layer_inputs, output_logits=False).hidden_states[0]
    embed = model.embed_tokens(blocks.input_ids)[0]
    return dict(anchor=anchor, previous_commit=commits[-1] if commits else None,
                positions=b["positions"].tolist(), context_start=max(0, anchor-WINDOW_LEFT),
                graph=bool(b["graph"]), observed_lattice="lattice" in b,
                prefix_ids_and_positions_match=True, embedding=summarize_error(embed, b["embeds"]),
                context_kv={key: summarize_error(value, b[key]) for key, value in observations.items()},
                hidden=summarize_error(hidden, b["hidden"]),
                hidden_slot_cosines=torch.nn.functional.cosine_similarity(
                    hidden.float(), b["hidden"].float(), dim=-1).tolist(),
                full_replay=head_comparison(model, hidden, b, b["ids"][:1]),
                same_hidden=head_comparison(model, b["hidden"], b, b["ids"][:1], isolate=True))


def verify_bindings(target, bindings):
    """The replay must use the same two separate teacher tables as the worker."""
    index = json.loads((target/"model.safetensors.index.json").read_text())["weight_map"]
    with safe_open(bindings, framework="pt", device="cpu") as tables:
        for alias, key in (("embed_tokens", "model.language_model.embed_tokens.weight"),
                           ("lm_head", "lm_head.weight")):
            with safe_open(target/index[key], framework="pt", device="cpu") as source:
                x, y = tables.get_tensor(alias), source.get_tensor(key)
                require(x.dtype == y.dtype == torch.bfloat16 and x.shape == y.shape == (248320, 2048)
                        and torch.equal(x.view(torch.int16), y.view(torch.int16)), f"wrong {alias} binding")


def capture(a, server, identity):
    import bench
    import sglang
    from sglang.srt.entrypoints.engine import Engine
    target = Path(server["model_path"])
    a.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    sources = bench.engine_sources(sglang, require_dmtp=True, require_qsa=True)
    bench.check_target(target, a.out)
    verify_bindings(target, a.bindings)
    tok = tokenizer(target)
    # Reuse the fixed, public synthetic prewarm source for exact length probes.
    if a.prompt_tokens:
        opts = SimpleNamespace(prewarm_contexts=str(a.prompt_tokens), context_length=server["context_length"])
        src, _ = bench.prewarm_plan(opts, tok)
        ids = src[:a.prompt_tokens]
    else:
        ids = prompt_ids(tok, PROMPT)
    require(len(ids) + a.max_new_tokens + WIDTH <= server["context_length"], "request exceeds context")
    if a.eager:
        server["disable_cuda_graph"] = True
    params = bench.params("greedy", a.max_new_tokens)

    class ProbeEngine(Engine):
        run_scheduler_process_func = staticmethod(
            partial(diagnostic_scheduler, str(a.out.resolve()), len(ids) + a.max_new_tokens))

    engine = ProbeEngine(**server)
    try:
        resolved, width = bench.inspect_engine(engine, server, "DFLASH")
        require(width == WIDTH and (not a.eager or resolved["disable_cuda_graph"]),
                "resolved engine differs from the probe")
        with bench.deadline(a.timeout):
            reply = engine.generate(input_ids=list(ids), sampling_params=dict(params))
        emitted = reply["output_ids"]
        counts = bench.check_counts(dict(input_tokens=len(ids), params=params,
                                         output_ids=emitted, meta=reply["meta_info"]), width)
    finally:
        engine.shutdown()
    save_file(dict(sequence=torch.tensor(ids + list(emitted), dtype=torch.long)), a.out/"request.safetensors")
    cases = [case for case in CASES if (a.out/f"{case}.safetensors").is_file()]
    require(CASES[0] in cases, "no DFlash block recorded")
    files = {key: bench.sha(a.out/f"{key}.safetensors") for key in ("request", *cases)}
    meta = dict(identity=identity, hardware=bench.hardware(sources), resolved=resolved,
                synthetic_input="prewarm_prefix" if a.prompt_tokens else "station",
                prompt_tokens=len(ids), prompt_hash=token_hash(ids), output_hash=token_hash(emitted),
                params=params, counts=counts, cases=cases, trace_sha256=files)
    atomic_json(a.out/"capture.json", meta)


def replay(a, draft, identity):
    import bench
    import specforge
    from train import materialize
    meta = bench.load(a.out/"capture.json")
    require(meta["identity"] == identity and meta["cases"] in ([CASES[0]], list(CASES)),
            "changed replay inputs or unrecognized capture")
    for key in ("request", *meta["cases"]):
        require(bench.sha(a.out/f"{key}.safetensors") == meta["trace_sha256"][key], "trace changed")
    sequence = load_file(a.out/"request.safetensors")["sequence"]
    n = meta["prompt_tokens"]
    require(token_hash(sequence[:n].tolist()) == meta["prompt_hash"]
            and token_hash(sequence[n:].tolist()) == meta["output_hash"], "changed request")
    sequence = sequence.to("cuda")
    model = materialize(draft, a.bindings, "sdpa", "cuda").eval()
    source = Path(specforge.__file__).resolve().parent
    sf_files = ["algorithms/objectives/inputs.py", "modeling/draft/models/dflash2.py",
                "modeling/draft/heads/candidate_selector.py", "modeling/draft/layers/attention/gqa.py",
                "modeling/draft/layers/conv/grouped_causal.py", "modeling/draft/layers/conv/triton.py"]
    report = dict(capture=meta, complete_pairs=len(meta["cases"]) == 2, replay_backend="sdpa",
                  specforge_sources={f: bench.sha(source/f) for f in sf_files}, variants={})
    for variant in (["training", "fused_conv"] if a.also_fused else ["training"]):
        if variant == "fused_conv":
            for layer in model.backbone.layers:
                layer.attention_conv.use_fused = layer.mlp_conv.use_fused = True
        rows = report["variants"][variant] = {}
        for case in meta["cases"]:
            block = load_file(a.out/f"{case}.safetensors", device="cuda:0")
            rows[case] = replay_block(model, block, sequence, n, case)
            print(json.dumps(dict(variant=variant, case=case, **rows[case]), allow_nan=False), flush=True)
        atomic_json(a.out/"report.json", report)
    return report["complete_pairs"]


def main(argv=None):
    import bench
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("run", "capture", "replay"))
    p.add_argument("--server", type=Path, required=True, help="Existing width-8 DFlash2 server JSON")
    p.add_argument("--out", type=Path, required=True, help="Private trace directory, new for capture")
    p.add_argument("--bindings", type=Path, default=Path("work/bindings.safetensors"))
    p.add_argument("--prompt-tokens", type=int, help="Exact length from the fixed synthetic prewarm source")
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--timeout", type=int, default=240)
    p.add_argument("--eager", action="store_true", help="Disable CUDA graphs for observed edge scores")
    p.add_argument("--also-fused", action="store_true", help="Repeat offline with SpecForge fused convolutions")
    a = p.parse_args(argv)
    if a.max_new_tokens < 10 or a.timeout < 1 or (a.prompt_tokens is not None and a.prompt_tokens < 1):
        p.error("expected max-new-tokens >= 10, positive timeout and positive prompt length")
    if a.action == "replay" and (a.eager or a.prompt_tokens is not None):
        p.error("capture options cannot change an existing trace")
    configured = SimpleNamespace(server=a.server, mode="candidate", context_length=bench.load(a.server)["context_length"])
    server, kind, weights, config = bench.configure(configured, None)
    draft = Path(server["speculative_draft_model_path"])
    cfg = bench.load(draft/"config.json")
    spec = cfg["dflash_config"]
    require(kind == "DFLASH" and bench.dflash_width(server) == WIDTH
            and cfg["architectures"] == ["DFlash2DraftModel"] and spec["block_size"] == WIDTH
            and cfg["sliding_window"] == WINDOW_LEFT + 1 and cfg["hidden_size"] == 2048
            and cfg["layer_types"] == ["sliding_attention"] * 5
            and spec["mask_token_id"] == MASK and spec["target_layer_ids"] == list(TAPS)
            and spec["selector_top_k"] == 16 and spec["selector_rank"] == 256
            and spec.get("output_multiplier", 1) == 1 and spec.get("final_logit_softcapping") is None
            and not spec.get("mtp_t1_residual"),
            "expected Qwen4 BF16 DFlash2 width 8 with the training taps and selector")
    identity = dict(teacher_revision=LOCK["teacher"]["revision"], target_taps=list(TAPS),
                    draft_sha256=weights, config_sha256=config, server_sha256=bench.sha(a.server),
                    bindings_sha256=bench.sha(a.bindings), diagnostic_sha256=bench.sha(__file__))
    if a.action != "replay":
        capture(a, server, identity)
    if a.action == "capture":
        complete = (a.out/f"{CASES[1]}.safetensors").is_file()
    else:
        complete = replay(a, draft, identity)
    if not complete:
        print("Incomplete coverage. No subsequent block after a partial acceptance. First block retained.")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
