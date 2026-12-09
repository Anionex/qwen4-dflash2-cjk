"""Four Qwen4 linear target graphs, chosen by whole-request coverage and per-block width.

Use engine_class(Engine) in the isolated launcher with the hotpath-qsa8 and dynamic
patches. The eight-row draft, confidence policy, actual target writes and GDN
commit all remain in the existing dynamic worker. No asynchronous device reads
are added. Only the two extra graphs bypass the ten sparse indexers.
"""
import json
import logging
import os
from pathlib import Path
from unittest.mock import patch

import dynamic_verify
from cover_qsa import GROUPS, RATIO, WIDTH, Route, audit, check, covers


def capture(worker, decoder, qsa, graph_type, width, columns):
    """Capture ordered complete groups. The fused KV kernel bounds every causal row and adds its tail."""
    runner = worker.target_worker.model_runner
    normal = runner.attn_backend, runner.decode_cuda_graph_runner
    workspace = runner.init_new_workspace
    indexed, fused = set(), set()
    kernel = qsa._try_fused_kv_attention

    def ordered(self, hidden_states, positions, forward_batch):
        idx = self.indexer
        check(forward_batch.forward_mode.is_target_verify() and hidden_states.shape[0] == width
              and idx.token_topk == GROUPS*RATIO and idx.block_topk == GROUPS
              and idx.compress_ratio == RATIO, "unexpected covered QSA geometry")
        indexed.add(idx.layer_id)
        return columns

    def strict(self, q, k, v, layer, forward_batch, indices):
        # QSA8 strict checks width 8. Enforce the same no-fallback contract on
        # native width 4. Both must consume the ordered compressed block table.
        check(forward_batch.forward_mode.is_target_verify()
              and forward_batch.spec_info.draft_token_num == width
              and indices.shape == (width, GROUPS) and indices.data_ptr() == columns.data_ptr()
              and self._uses_block_indices(indices), "covered graph lost its ordered QSA table")
        output = kernel(self, q, k, v, layer, forward_batch, indices)
        check(output is not None, f"missing fused QSA verification at width {width}")
        fused.add(layer.layer_id)
        return output

    try:
        with patch.object(decoder, "_compute_qsa_topk_indices", ordered), \
                patch.object(qsa, "_try_fused_kv_attention", strict):
            if width == 4:
                # Includes get_context().override(4) while constructing both
                # the new backend and its graph, then restores the global width.
                backend, graph = dynamic_verify.short_graph(runner)
            else:
                check(width == WIDTH, "unsupported target width")
                backend = runner._get_attention_backend(init_new_workspace=True)
                check(backend is not normal[0] and hasattr(backend, "update_mamba_state_after_mtp_verify"),
                      "missing independent covered QSA/GDN backend")
                runner.attn_backend = backend
                graph = graph_type(runner, attn_backend=backend, speculative_num_draft_tokens=width)
        check(len(indexed) == 10 and indexed == fused and graph.captured_req_width == width
              and graph.attn_backend is backend, "incomplete QSA coverage or wrong capture width")
        return backend, graph
    finally:
        runner.attn_backend, runner.decode_cuda_graph_runner = normal
        runner.init_new_workspace = workspace


class Dispatch:
    """Select the graph family at prefill. The dynamic controller chooses its width on every step."""
    def __init__(self, worker, general, covered):
        self.dynamic = worker._dynamic_verify
        self.runner = worker.target_worker.model_runner
        self.general, self.covered = general, covered
        self.forward = worker.forward_batch_generation
        self.route = Route()
        self.active = self.launched = None
        self.trace = None
        if name := os.getenv("SGLANG_Q4_COVER_TRACE"):
            path = Path(name)
            path.parent.mkdir(parents=True, exist_ok=True)
            self.trace = path.open("a", encoding="utf8", buffering=1)

    def guard(self, covered, width, pair):
        backend, graph = pair
        execute, can_run = graph.execute, graph.can_run_graph
        d, runner, route = self.dynamic, self.runner, self.route

        def matches(fb):
            return (self.active is covered and route.short is covered
                    and runner.decode_cuda_graph_runner is graph and runner.attn_backend is backend
                    and graph.attn_backend is backend and graph.captured_req_width == width
                    and fb.spec_info.draft_token_num == width and fb.input_ids.numel() == width)

        def eligible(forward_batch):
            ok = can_run(forward_batch)
            if forward_batch.forward_mode.is_target_verify():
                # Early metadata staging may probe either width. It must never
                # prepare the other family's graph or fall back to eager QSA.
                check(ok and matches(forward_batch), "wrong QSA family or unavailable verification graph")
            return ok

        def guarded(forward_batch, *args, **kwargs):
            if forward_batch.forward_mode.is_idle() and self.active is None and not covered:
                return execute(forward_batch, *args, **kwargs)
            check(forward_batch.forward_mode.is_target_verify() and matches(forward_batch)
                  and self.launched is None and d.request == route.rid and d.step == route.step
                  and d.width == width, "wrong or repeated QSA target graph launch")
            output = execute(forward_batch, *args, **kwargs)
            self.launched = width
            return output

        graph.can_run_graph = eligible
        graph.execute = guarded

    def family(self, pairs):
        self.dynamic.full, self.dynamic.short = pairs[8], pairs[4]
        self.runner.attn_backend, self.runner.decode_cuda_graph_runner = pairs[8]

    def __call__(self, batch, *args, **kwargs):
        check(self.active is None, "reentrant target dispatch")
        if batch.forward_mode.is_idle():
            return self.forward(batch, *args, **kwargs)
        check(len(batch.reqs) == 1 and batch.sampling_info.facts.all_greedy
              and not batch.return_logprob and batch.hisparse_coordinator is None,
              "dynamic coverage needs one greedy text request")
        req, = batch.reqs
        route, d, runner = self.route, self.dynamic, self.runner
        if batch.forward_mode.is_extend() or batch.is_extend_in_batch:
            n = batch.input_ids.numel()
            check(list(batch.prefix_lens) == [0] and list(batch.extend_lens) == [n]
                  and not getattr(req, "multimodal_inputs", None), "expected full uncached text prefill")
            route.begin(req.rid, n, req.sampling_params.max_new_tokens)
            # Prefill always uses the original indexer, including short prompts.
            self.family(self.general)
            if self.trace:
                print(json.dumps(dict(rid=route.rid, prompt=n, cap=route.limit, covered=route.short)),
                      file=self.trace)
            result = self.forward(batch, *args, **kwargs)
            check(d.step == 0 and d.request is None, "dynamic controller did not reset on prefill")
            return result
        check(req.sampling_params.max_new_tokens == route.limit, "request output limit changed")
        self.active = route.advance(req.rid)
        self.launched = None
        selected = self.covered if self.active else self.general
        self.family(selected)
        try:
            result = self.forward(batch, *args, **kwargs)
            check(result.can_run_cuda_graph and self.launched in (4, 8)
                  and self.launched == d.width == result.speculative_num_draft_tokens
                  and d.step == route.step and d.request == route.rid
                  and runner.decode_cuda_graph_runner is selected[8][1] and runner.attn_backend is selected[8][0],
                  "missing target graph, wrong width or unfinished dynamic commit")
            return result
        finally:
            self.active = self.launched = None
            self.family(self.general)


class Witness:
    """Attach the actual graph route to the existing per-launch dynamic trace."""
    def __init__(self, trace, dispatch):
        self.trace, self.dispatch = trace, dispatch

    def write(self, line):
        s = self.dispatch
        check(s.active is not None and s.launched in (4, 8) and line.startswith("{"),
              "dynamic trace without a witnessed target replay")
        route = "true" if s.active else "false"
        return self.trace.write(f'{{"qsa_covered":{route},"qsa_graph_width":{s.launched},'+line[1:])

    def __getattr__(self, name):
        return getattr(self.trace, name)


def install(worker, decoder, qsa, graph_type):
    import torch

    d = getattr(worker, "_dynamic_verify", None)
    runner = worker.target_worker.model_runner
    check(d is not None and d.runner is runner and d.mode == "dual" and worker.block_size == WIDTH
          and worker.selector is not None and os.getenv("SGLANG_Q4_HOTPATH_QSA8") == "strict"
          and runner.attn_backend is d.full[0] and runner.decode_cuda_graph_runner is d.full[1],
          "expected strict QSA8 with a dual-width dynamic worker")
    general = {8: d.full, 4: d.short}
    for w, (backend, graph) in general.items():
        check(graph.attn_backend is backend and graph.captured_req_width == w,
              "missing original indexed verification graph")
    # The decoder and sparse backend are patched only inside each extra capture.
    # These two read-only tables must stay alive for the lifetime of the graphs.
    columns = {w: torch.arange(GROUPS, device=worker.device, dtype=torch.int32).repeat(w, 1)
               for w in (8, 4)}
    covered = {w: capture(worker, decoder, qsa, graph_type, w, columns[w]) for w in (8, 4)}
    pairs = [*general.values(), *covered.values()]
    check(all(len({id(pair[i]) for pair in pairs}) == 4 for i in (0, 1)),
          "the four graph runners and attention backends must be independent")
    worker._q4_coverage_columns = columns
    router = Dispatch(worker, general, covered)
    for short, family in ((False, general), (True, covered)):
        for width, pair in family.items():
            router.guard(short, width, pair)
    if d.trace is not None:
        d.trace = Witness(d.trace, router)
    worker.forward_batch_generation = router
    logging.getLogger(__name__).warning("Q4_COVER_DYNAMIC captured indexed and covered targets at widths 4 and 8")


def scheduler_process(*args, **kwargs):
    from sglang.srt.managers.scheduler import run_scheduler_process
    from sglang.srt.models.qwen4_exp import Qwen4ExpAttentionDecoderLayer
    from sglang.srt.layers.attention.qwen_sparse_attn_backend import QwenSparseAttnBackend
    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import DecodeCudaGraphRunner
    from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
    original = DFlashWorkerV2.init_cuda_graphs

    def init(worker):
        original(worker)
        install(worker, Qwen4ExpAttentionDecoderLayer, QwenSparseAttnBackend, DecodeCudaGraphRunner)

    with patch.object(DFlashWorkerV2, "init_cuda_graphs", init):
        return run_scheduler_process(*args, **kwargs)


def engine_class(base):
    class FourGraphEngine(base):
        run_scheduler_process_func = staticmethod(scheduler_process)
    return FourGraphEngine
