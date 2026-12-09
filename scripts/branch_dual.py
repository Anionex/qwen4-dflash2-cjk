"""Greedy dual-graph validation. Same CLI as branch_fast.py.

A shared draft graph computes both the unmodified walk and the seven-node
proposal. The target has two separately captured attention backends. Select
one route at full prefill and reject any missed graph or stale draft choice.
"""
from contextlib import nullcontext
from functools import partial
import logging
from unittest.mock import patch

import torch

import bench
import branch_engine as engine
import branch_fast as fast
import branch_tree_bench as launcher
from branch_runtime import WIDTH, require
from branch_tree import eligible


def greedy(ids, scores):
    """Unshifted DFlash2 conditional top-1 walk on the same selector lattice."""
    edges = scores[0].argmax(-1)
    path = [edges[0, :1]]
    for pos in range(1, WIDTH-1):
        path.append(edges[pos].index_select(0, path[-1]))
    return ids[0].gather(1, torch.cat(path).view(WIDTH-1, 1)).view(-1)


class DualTree(fast.FastTree):
    def __init__(self, device, policy="mass7"):
        super().__init__(device, policy)
        self.route = self.nodes.new_ones(1)
        self.executed = self.nodes.new_zeros(1)

    def propose(self, ids, scores):
        nodes = super().propose(ids, scores)
        linear = greedy(ids, scores) if self.policy != "chain7" else nodes
        # The graph reads one scalar at a fixed address on every replay.
        # Both tensors have independent storage until this selection.
        self.executed.copy_(self.route)
        return torch.where(self.route > 0, nodes, linear)


class DualSession(fast.FastSession):
    def __init__(self, device, policy):
        super().__init__(device, policy)
        self.stamps = self.tree.nodes.new_empty((32768+WIDTH, 1))
        self.draft_graphs = self.target_graphs = 0
        self.in_decode = False

    def begin(self, rid, prompt, cap):
        super().begin(rid, prompt, cap)
        self.draft_graphs = self.target_graphs = 0
        self.tree.route.fill_(self.serial if self.active else -self.serial)
        self.tree.executed.zero_()

    def record(self, result):
        require(self.in_decode and result.can_run_cuda_graph
                and self.draft_graphs == self.target_graphs+1
                and self.target_graphs < len(self.stamps), "dual route missed a model graph")
        self.stamps[self.target_graphs].copy_(self.tree.executed)
        self.target_graphs += 1
        super().record(result)

    def snapshot(self):
        snap = super().snapshot()
        mark = self.serial if self.active else -self.serial
        require(self.target_graphs == self.draft_graphs and not self.eager and not self.eager_target
                and self.steps == (self.target_graphs if self.active else 0)
                and all(x == mark for x in self.stamps[:self.target_graphs, 0].tolist()),
                "stale route stamp or missing dual graph")
        return dict(**snap, draft_graphs=self.draft_graphs, target_graphs=self.target_graphs)


def capture_linear(worker, ctx, graph_type):
    """Capture a standalone linear target graph while all tree hooks are inactive."""
    target = worker.target_worker.model_runner
    draft = worker.draft_model_runner
    tree = target.attn_backend, target.decode_cuda_graph_runner
    draft_graph = draft.decode_cuda_graph_runner
    require(ctx.active and ctx.rid is None and tree[1] is not None and tree[1].attn_backend is tree[0]
            and tree[1].captured_req_width == WIDTH and draft_graph is not None
            and worker._draft_sampler is not None, "missing initial target or draft graph")
    saved_workspace = target.init_new_workspace
    try:
        ctx.active = False
        backend = target._get_attention_backend(init_new_workspace=True)
        require(backend is not tree[0] and hasattr(backend, "update_mamba_state_after_mtp_verify"),
                "the linear target needs independent attention metadata")
        target.attn_backend = backend
        graph = graph_type(target, attn_backend=backend, speculative_num_draft_tokens=WIDTH)
        require(graph is not tree[1] and graph.attn_backend is backend and graph.captured_req_width == WIDTH,
                "wrong secondary graph or attention backend")
    finally:
        target.init_new_workspace = saved_workspace
        target.attn_backend, target.decode_cuda_graph_runner = tree
        ctx.active = True
    linear = backend, graph
    logging.getLogger(__name__).warning("Q4_TREE_DUAL captured short-tree and full linear targets, shared draft")
    shared_draft = draft.forward
    run = worker.forward_batch_generation

    def track_draft(*args, **kwargs):
        result = shared_draft(*args, **kwargs)
        if ctx.in_decode:
            require(draft.decode_cuda_graph_runner is draft_graph and result.can_run_graph,
                    "shared draft missed its captured graph")
            ctx.draft_graphs += 1
        return result

    def routed(batch, *args, **kwargs):
        if batch.forward_mode.is_idle():
            return run(batch, *args, **kwargs)
        require(len(batch.reqs) == 1 and not ctx.in_decode, "overlapping dual-route dispatch")
        req, = batch.reqs
        prefill = batch.forward_mode.is_extend() or batch.is_extend_in_batch
        if prefill:
            short = eligible(batch.input_ids.numel(), req.sampling_params.max_new_tokens)
        else:
            require(ctx.rid == req.rid and ctx.rid is not None, "dual route changed between requests")
            short = ctx.active
        selected = tree if short else linear
        # Install the pair before preparing *any* batch metadata, including
        # prefill. The model's native loader stages every replay's inputs.
        target.attn_backend, target.decode_cuda_graph_runner = selected
        ctx.in_decode = not prefill
        try:
            result = run(batch, *args, **kwargs)
            require(ctx.active == short and ctx.rid == req.rid and target.attn_backend is selected[0]
                    and target.decode_cuda_graph_runner is selected[1], "dual target changed mid-request")
            return result
        finally:
            ctx.in_decode = False
            target.attn_backend, target.decode_cuda_graph_runner = tree

    draft.forward = track_draft
    worker.forward_batch_generation = routed


def scheduler(policy, *args, **kwargs):
    original = engine.install_worker

    def install(worker, module, policy, steps):
        ctx = original(worker, module, policy, steps)
        initial_capture = worker.init_cuda_graphs

        def capture():
            initial_capture()
            from sglang.srt.model_executor.runner.decode_cuda_graph_runner import DecodeCudaGraphRunner
            capture_linear(worker, ctx, DecodeCudaGraphRunner)

        worker.init_cuda_graphs = capture
        return ctx

    # The guarded secondary graph replaces the eager fallback for this
    # scheduler only. All tree hooks still bypass the full linear path.
    with (patch.object(fast, "FastTree", DualTree), patch.object(fast, "FastSession", DualSession),
          patch.object(engine, "linear_eager", lambda *runners: nullcontext()),
          patch.object(engine, "install_worker", install)):
        return fast.scheduler(policy, *args, **kwargs)


def engine_class(base, policy):
    class DualEngine(base):
        run_scheduler_process_func = staticmethod(partial(scheduler, policy))
    return DualEngine


def counters(snap, row, policy, base=launcher.summarize):
    stats = base(snap, row, policy)
    count = snap["target_graphs"]
    require(count == snap["draft_graphs"] and count >= stats["verifies"]
            and not snap["eager"] and not snap["eager_target"]
            and (not snap["tree"] or len(snap["rounds"]) == count), "dual graph counters disagree")
    stats.update(route="tree" if snap["tree"] else "linear_graph",
                 discarded_overlap=count-stats["verifies"],
                 target_graphs_launched=count, draft_graphs_launched=count)
    return stats


def aggregate(rows, policy, base=launcher.aggregate):
    # Reuse the same accounting implementation for both versions. Only the
    # private adapter uses its original key. Output always says linear_graph.
    prepared = []
    for row in rows:
        stats = row["tree"]
        require(stats["route"] in ("tree", "linear_graph"), "mixed dual and eager ledgers")
        if stats["route"] == "linear_graph":
            row = dict(row, tree=dict(stats, route="linear_eager"))
        prepared.append(row)
    result = base(prepared, policy)
    if "linear_eager" in result:
        result["linear_graph"] = result.pop("linear_eager")
    return result


def main(argv=None):
    original = bench.engine_sources

    def sources(*a, **kw):
        return {**original(*a, **kw), "tree/branch_dual.py": bench.sha(__file__)}

    with (patch.object(fast, "engine_class", engine_class),
          patch.object(launcher, "summarize", counters), patch.object(launcher, "aggregate", aggregate),
          patch.object(bench, "engine_sources", sources)):
        fast.main(argv)


if __name__ == "__main__":
    main()
