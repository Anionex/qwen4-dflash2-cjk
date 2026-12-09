"""Single-request greedy Qwen4 DFlash2 dense target verification at four or eight rows."""
import json
import logging
import os
from pathlib import Path


def path_mass(candidate_ids, scores, tokens):
    """P(path[0:4]) at T=1, gathered from the actual predecessor rows, before greedy one-hot."""
    import torch
    if (candidate_ids.ndim != 3 or candidate_ids.shape[1] < 4
            or scores.shape != (*candidate_ids.shape, candidate_ids.shape[-1])
            or tokens.shape != candidate_ids.shape[:2]):
        raise ValueError("incompatible DFlash2 selector lattice")
    path = (candidate_ids[:, :4] == tokens[:, :4, None]).int().argmax(-1)
    pred = torch.cat((torch.zeros_like(path[:, :1]), path[:, :3]), 1)
    rows = scores[:, :4].gather(2, pred[..., None, None].expand(-1, -1, 1, scores.shape[-1]))
    p = rows.squeeze(2).float().softmax(-1).gather(2, path[..., None])
    return p.squeeze(-1).prod(-1)


def choose(policy, threshold, step, previous, mass=None):
    """Previous counts correct drafts, excluding the teacher's bonus token."""
    if policy == "confidence":
        if not 0 < threshold < 1 or mass is not None and not 0 <= mass <= 1:
            raise ValueError("invalid selector confidence or threshold")
        return 4 if mass is not None and mass < threshold else 8
    if policy == "fixed4":
        return 4
    if policy == "fixed8":
        return 8
    if policy == "alternate":
        return 4 if step % 2 else 8
    if policy != "previous" or not 1 <= threshold <= 3:
        raise ValueError("invalid dynamic verification policy or threshold")
    return 8 if previous is None or previous >= threshold else 4


def short_graph(runner):
    """Mirror EagleWorkerV2's second target backend and graph, sharing the KV pools."""
    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import DecodeCudaGraphRunner
    from sglang.srt.runtime_context import get_context, get_spec

    full = (runner.attn_backend, runner.decode_cuda_graph_runner)
    old_workspace = runner.init_new_workspace
    old_width = get_spec().speculative_num_draft_tokens
    if old_width != 8 or full[1] is None or full[1].captured_req_width != 8:
        raise RuntimeError("dynamic dual capture needs an existing eight-row target graph")
    ctx = get_context()
    ctx.override("q4_dynamic.capture", speculative_num_draft_tokens=4)
    try:
        backend = runner._get_attention_backend(init_new_workspace=True)
        if backend is full[0] or not hasattr(backend, "update_mamba_state_after_mtp_verify"):
            raise RuntimeError("missing independent QSA/GDN metadata for four-row verification")
        runner.attn_backend = backend
        graph = DecodeCudaGraphRunner(runner, attn_backend=backend, speculative_num_draft_tokens=4)
        if graph.captured_req_width != 4 or graph.attn_backend is not backend:
            raise RuntimeError("short target graph did not capture the four-row backend")
        return backend, graph
    finally:
        runner.attn_backend, runner.decode_cuda_graph_runner = full
        runner.init_new_workspace = old_workspace
        ctx.override("q4_dynamic.restore", speculative_num_draft_tokens=old_width)


class DynamicVerify:
    """Keep draft allocation at eight. Use the completed request's host counters, never a GPU readback."""

    def __init__(self, worker):
        import torch
        from sglang.srt.runtime_context import get_parallel, get_schedule

        self.mode = os.environ["Q4_DYNAMIC_VERIFY"]
        self.policy = os.getenv("Q4_DYNAMIC_POLICY", "confidence")
        self.threshold = float(os.getenv("Q4_DYNAMIC_THRESHOLD", ".25" if self.policy == "confidence" else "2"))
        self.sync = os.getenv("Q4_DYNAMIC_SYNC", "current")
        if self.sync not in ("current", "lagged"):
            raise ValueError("Q4_DYNAMIC_SYNC must be current or lagged")
        if self.mode not in ("dual", "hybrid"):
            raise ValueError("Q4_DYNAMIC_VERIFY must be dual or hybrid")
        choose(self.policy, self.threshold, 0, None)
        args = worker.server_args
        if (worker.block_size != 8 or worker.selector is None or worker.corrector is not None
                or worker._runtime is not None or worker._verify_planner is not None
                or not worker._need_mamba_verify_commit or get_parallel().attn_dp_enabled
                or args.tp_size != 1 or args.pp_size != 1 or args.max_running_requests != 1
                or not args.disable_radix_cache):
            raise RuntimeError("expected one Qwen4 DFlash2 request, TP=PP=1, width 8, static layout, no radix cache")
        self.overlap = bool(get_schedule().launches_before_result)
        self.runner = worker.target_worker.model_runner
        self.full = (self.runner.attn_backend, self.runner.decode_cuda_graph_runner)
        self.short = short_graph(self.runner) if self.mode == "dual" else self.full
        self.caps = {k: torch.tensor([k], dtype=torch.int32, device=worker.device) for k in (4, 8)}
        self.probe = self.policy == "confidence"
        if self.probe:
            if worker._fused_select is not None:
                raise RuntimeError("confidence requires SGLANG_DISABLE_DFLASH2_FUSED_SELECT=1")
            self.events = [torch.cuda.Event(), torch.cuda.Event()]
            self.host = [torch.empty(1, dtype=torch.float32, pin_memory=True) for _ in range(2)]
        self.trace = None
        if name := os.getenv("Q4_DYNAMIC_TRACE"):
            path = Path(name)
            path.parent.mkdir(parents=True, exist_ok=True)
            self.trace = path.open("a", encoding="utf8", buffering=1)
        self.reset()
        logging.getLogger(__name__).info(
            "Q4_DYNAMIC_VERIFY mode=%s policy=%s threshold=%d overlap=%s",
            self.mode, self.policy, self.threshold, self.overlap,
        )

    def reset(self):
        self.runner.attn_backend, self.runner.decode_cuda_graph_runner = self.full
        self.request = None
        self.step = self.seen = self.total = 0
        self.previous = None
        self.staged = self.mass = self.mass_step = None

    def stage(self, value):
        """Start a pinned scalar copy on the draft stream before preparing the verify window."""
        if not self.probe:
            return
        if value is None or value.numel() != 1:
            raise RuntimeError("greedy DFlash2 selector confidence was not computed")
        i = self.step % 2
        self.host[i].copy_(value.reshape(1), non_blocking=True)
        self.events[i].record()
        self.staged = self.step

    def select(self, batch):
        facts = batch.sampling_info.facts
        if (len(batch.reqs) != 1 or batch.seq_lens.numel() != 1 or not facts.all_greedy
                or batch.hisparse_coordinator is not None or batch.return_logprob
                or facts.grammar or facts.custom_logit_processor):
            raise RuntimeError("dynamic verification supports only one plain greedy request")
        req = batch.reqs[0]
        if self.request is None:
            self.request = req.rid
        if self.request != req.rid:
            raise RuntimeError("dynamic request changed without prefill")
        # The stock scheduler publishes these counters as it settles each block.
        # With overlap there can be one additional launched, not-yet-settled block.
        seen, total = req.spec_verify_ct, req.spec_num_correct_drafts
        if not (0 <= self.step - seen <= int(self.overlap) and self.seen <= seen <= self.seen + 1):
            raise RuntimeError(f"unexpected host verification history: {self.step=} {seen=} {self.seen=}")
        if seen > self.seen:
            self.previous = total - self.total
            if not 0 <= self.previous <= 7:
                raise RuntimeError("invalid previous acceptance count")
        elif total != self.total:
            raise RuntimeError("acceptance counters changed without a completed verify")
        self.seen, self.total = seen, total
        if self.probe:
            if self.staged != self.step:
                raise RuntimeError("missing fresh selector confidence")
            self.mass = self.mass_step = None
            source = self.step - int(self.sync == "lagged")
            if source >= 0:
                event = self.events[source % 2]
                if self.sync == "current":
                    event.synchronize()
                if self.sync == "current" or event.query():
                    self.mass, self.mass_step = float(self.host[source % 2][0]), source + 1
        self.width = choose(self.policy, self.threshold, self.step, self.previous, self.mass)
        self.runner.attn_backend, self.runner.decode_cuda_graph_runner = (
            self.short if self.width == 4 else self.full
        )
        self.step += 1
        return self.width

    def check(self, forward, output):
        """Reject a wrong graph, padded target, or incomplete KV write window."""
        torch_rows = output.logits_output
        sizes = {
            "input_rows": forward.input_ids.numel(),
            "position_rows": forward.positions.numel(),
            "kv_rows": forward.out_cache_loc.numel(),
            "draft_token_num": forward.spec_info.draft_token_num,
            "request_width": forward.spec_info.num_tokens_per_req,
            "logit_rows": torch_rows.next_token_logits.shape[0],
            "hidden_rows": torch_rows.hidden_states.shape[0],
        }
        graph = self.runner.decode_cuda_graph_runner
        captured = graph.captured_req_width if output.can_run_cuda_graph else None
        if (any(n != self.width for n in sizes.values())
                or captured not in (None, self.width) or self.mode == "dual" and captured is None):
            raise RuntimeError(f"target verification width mismatch {self.width=} {sizes=} {captured=}")
        if self.trace is not None:
            self.trace.write(json.dumps(dict(
                rid=self.request, step=self.step, mode=self.mode, policy=self.policy, threshold=self.threshold,
                overlap=self.overlap, completed=self.seen, previous=self.previous, correct_total=self.total,
                sync=self.sync, confidence=self.mass, confidence_step=self.mass_step,
                width=self.width, graph_width=captured, **sizes,
            ), separators=(",", ":")) + "\n")

    def finish(self):
        """Restore the standard backend only after GDN has committed its state."""
        self.runner.attn_backend, self.runner.decode_cuda_graph_runner = self.full
