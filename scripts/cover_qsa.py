"""Qwen4 linear verification with a second CUDA graph for short, uncached text requests."""
import json
import logging
import os
from pathlib import Path
from unittest.mock import patch

WIDTH = 8
GROUPS = 512
RATIO = 4


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def covers(prompt, limit):
    # Reserve the final full verification and a discarded overlap launch.
    return (type(prompt) is int and type(limit) is int and min(prompt, limit) > 0
            and prompt + limit + 2*WIDTH <= GROUPS*RATIO)


class Route:
    def __init__(self):
        self.rid = None
        self.short = False
        self.step = 0

    def begin(self, rid, prompt, limit):
        check(rid and type(prompt) is int and prompt > 0 and type(limit) is int and limit > 0,
              "invalid generation lengths or request ID")
        self.short = covers(prompt, limit)
        self.rid, self.prompt, self.limit, self.step = rid, prompt, limit, 0

    def advance(self, rid):
        check(rid and rid == self.rid and self.step < self.limit+1,
              "request mismatch or decode after the overlap allowance")
        self.step += 1
        return self.short


def install(worker, decoder, graph_type):
    import torch
    runner = worker.target_worker.model_runner
    normal = runner.attn_backend, runner.decode_cuda_graph_runner
    check(worker.block_size == WIDTH and worker.selector is not None and normal[1] is not None
          and normal[1].captured_req_width == WIDTH and normal[1].attn_backend is normal[0]
          and os.environ.get("SGLANG_Q4_HOTPATH_QSA8") == "strict",
          "expected strict one-chain width-8 QSA verification")
    # fast_topk returns ordered blocks when all complete groups fit. The fused
    # kernel masks these columns by each row length and appends the partial tail.
    columns = torch.arange(GROUPS, device=worker.device, dtype=torch.int32).repeat(WIDTH, 1)
    layers = set()

    def ordered(self, hidden_states, positions, forward_batch):
        check(forward_batch.forward_mode.is_target_verify() and hidden_states.shape[0] == WIDTH
              and self.indexer.token_topk == GROUPS*RATIO and self.indexer.block_topk == GROUPS
              and self.indexer.compress_ratio == RATIO, "unexpected short-graph geometry")
        layers.add(self.indexer.layer_id)
        return columns

    old = runner.init_new_workspace
    try:
        backend = runner._get_attention_backend(init_new_workspace=True)
        check(backend is not normal[0] and hasattr(backend, "update_mamba_state_after_mtp_verify"),
              "expected independent sparse attention and recurrent metadata")
        runner.attn_backend = backend
        with patch.object(decoder, "_compute_qsa_topk_indices", ordered):
            graph = graph_type(runner, attn_backend=backend, speculative_num_draft_tokens=WIDTH)
        check(graph.captured_req_width == WIDTH and graph.attn_backend is backend
              and len(layers) == 10, f"expected 10 captured sparse layers, saw {sorted(layers)}")
    finally:
        runner.init_new_workspace = old
        runner.attn_backend, runner.decode_cuda_graph_runner = normal
    covered = backend, graph
    logger = logging.getLogger(__name__)
    logger.warning("Q4_COVER second graph captured with %d sparse layers", len(layers))
    # Keep graph-owned tensor storage alive even if no Python callbacks run.
    worker._q4_coverage_columns = columns
    state = Route()
    forward = worker.forward_batch_generation
    trace = None
    if name := os.getenv("SGLANG_Q4_COVER_TRACE"):
        trace = Path(name).open("a", encoding="utf8", buffering=1)

    def wrapped(batch, *args, **kwargs):
        if batch.forward_mode.is_idle():
            return forward(batch, *args, **kwargs)
        check(len(batch.reqs) == 1 and batch.sampling_info.facts.all_greedy
              and not batch.return_logprob and batch.hisparse_coordinator is None,
              "coverage experiment requires a single greedy text request")
        req, = batch.reqs
        prefill = batch.forward_mode.is_extend() or batch.is_extend_in_batch
        if prefill:
            n = batch.input_ids.numel()
            check(list(batch.prefix_lens) == [0] and list(batch.extend_lens) == [n]
                  and not getattr(req, "multimodal_inputs", None), "expected full uncached text prefill")
            state.begin(req.rid, n, req.sampling_params.max_new_tokens)
            if trace:
                print(json.dumps(dict(rid=state.rid, prompt=n, cap=state.limit,
                                      covered=state.short)), file=trace)
            return forward(batch, *args, **kwargs)
        active = state.advance(req.rid)
        if not active:
            return forward(batch, *args, **kwargs)
        runner.attn_backend, runner.decode_cuda_graph_runner = covered
        try:
            result = forward(batch, *args, **kwargs)
            # A short request never materializes decode index keys. It cannot
            # transition to a general sparse path after taking this branch.
            check(result.can_run_cuda_graph and runner.decode_cuda_graph_runner is graph
                  and runner.attn_backend is backend, "covered request missed its captured graph")
            return result
        finally:
            runner.attn_backend, runner.decode_cuda_graph_runner = normal

    worker.forward_batch_generation = wrapped


def scheduler_process(*args, **kwargs):
    from sglang.srt.managers.scheduler import run_scheduler_process
    from sglang.srt.models.qwen4_exp import Qwen4ExpAttentionDecoderLayer
    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import DecodeCudaGraphRunner
    from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
    init = DFlashWorkerV2.init_cuda_graphs

    def capture(self):
        init(self)
        install(self, Qwen4ExpAttentionDecoderLayer, DecodeCudaGraphRunner)

    with patch.object(DFlashWorkerV2, "init_cuda_graphs", capture):
        return run_scheduler_process(*args, **kwargs)


def engine_class(base):
    class CoverageEngine(base):
        run_scheduler_process_func = staticmethod(scheduler_process)
    return CoverageEngine


def audit(trace, raw):
    from bench import input_count, read_rows
    from bench_report import rate
    log = list(read_rows(trace))
    by_id = {r["rid"]: r for r in log}
    check(len(by_id) == len(log), "duplicate request in coverage trace")
    groups = {"covered": [], "general": []}
    for row in read_rows(raw):
        entry = by_id.pop(row["meta"]["id"])
        n, cap = input_count(row), row["params"]["max_new_tokens"]
        check((entry["prompt"], entry["cap"], entry["covered"]) == (n, cap, covers(n, cap)),
              "route differs from the scheduled prompt or output limit")
        if row["role"] == "measure":
            groups["covered" if covers(n, cap) else "general"].append(row)
    return dict(routes={k: dict(requests=len(rows), **rate(rows)) for k, rows in groups.items() if rows},
                auxiliary=len(by_id))


if __name__ == "__main__":
    import argparse
    from common import atomic_json
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trace", type=Path, required=True)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    result = audit(a.trace, a.raw)
    atomic_json(a.out, result)
    print(json.dumps(result))
