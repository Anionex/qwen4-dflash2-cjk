"""Single-request tree verification overlay for the pinned Qwen4 SGLang worker.

Installed in the experiment's scheduler process only, before graph capture.
All eight verify rows remain real target-model rows. The attention layouts,
recurrent snapshots and selected path are the only tree-specific state.
"""
from contextlib import contextmanager, nullcontext
from functools import partial

import torch

from branch_runtime import K, WIDTH, require
from branch_tree import BUDGET, SCHEMA, Tree, compact, eligible


class Session:
    """The route is immutable for one request, including speculative overlap."""
    def __init__(self, device, policy):
        self.tree = Tree(device, policy)
        self.active = True  # Capture the fast path, run longer requests eagerly.
        self.rid = None
        self.serial = self.steps = self.eager = self.eager_target = 0
        self.prompt = self.cap = 0
        self.log = self.tree.nodes.new_empty((BUDGET, 10))
        self.choice = self.locations = self.buffers = None
        self.committed = self.appended = False

    def begin(self, rid, prompt, cap):
        require(rid and type(prompt) is int and type(cap) is int and prompt > 0 and cap > 0,
                "invalid tree prefill")
        self.active = eligible(prompt, cap)
        self.rid, self.prompt, self.cap = rid, prompt, cap
        self.serial += 1
        self.steps = self.eager = self.eager_target = 0
        self.choice = self.locations = None
        self.committed = self.appended = False

    def start_round(self, rid):
        require(self.rid is not None and rid == self.rid, "tree decode without matching prefill")
        self.choice = self.locations = None
        self.committed = self.appended = False

    def record(self, result):
        if not self.active:
            return
        require(self.committed and self.appended and self.steps < BUDGET,
                "missing recurrent, KV or target-feature commit")
        tree, choice = self.tree, self.choice
        # Defer the only device readback until after Engine.generate returns.
        lane = tree.lane.index_select(0, choice.endpoint)
        main = torch.where(tree.lane == 0, tree.depth, 0).amax().view(1)
        parents = (tree.actual_parents[0] == tree.parents).all().view(1)
        aligned = ((choice.depth + 1 == result.accept_lens)
                   & (result.new_seq_lens == self.prefix + result.accept_lens))
        torch.cat((result.accept_lens.long(), self.prefix.long(), lane, choice.endpoint,
                   main, tree.depth.amax().view(1), (tree.lane != 0).sum().view(1),
                   parents.long(), aligned.long(), choice.depth), out=self.log[self.steps])
        self.steps += 1

    def snapshot(self):
        if self.log.is_cuda:
            torch.cuda.synchronize(self.log.device)
        rows = []
        expected = self.prompt
        for n, pos, lane, row, main, max_depth, forks, parents, aligned, depth in self.log[:self.steps].tolist():
            require(pos == expected and pos+WIDTH <= BUDGET and parents == aligned == 1
                    and 1 <= n == depth+1 <= max_depth+1 <= WIDTH
                    and 0 <= lane <= 3 and depth <= row < WIDTH and main + forks == WIDTH-1
                    and (not lane or forks) and (lane or depth <= main),
                    "tree path, native GDN parent or commit mismatch")
            rows.append([n, lane, row, main, max_depth, forks])
            expected += n
        return dict(schema=SCHEMA, policy=self.tree.policy, rid=self.rid, serial=self.serial,
                    tree=self.active, prompt=self.prompt, cap=self.cap, rounds=rows,
                    eager=self.eager, eager_target=self.eager_target)


@contextmanager
def linear_eager(*runners):
    """Do not replay tree-specialized target or draft graphs for a long request."""
    graphs = [r.decode_cuda_graph_runner for r in runners]
    try:
        for r in runners:
            r.decode_cuda_graph_runner = None
        yield
    finally:
        for r, graph in zip(runners, graphs):
            r.decode_cuda_graph_runner = graph


def target_buffers(pool):
    layers = sorted(pool.full_attention_layer_id_mapping)
    require(layers == list(range(3, 40, 4)), "unexpected Qwen4 full-attention layers")
    result = []
    for layer in layers:
        view = pool.layer_router.read(layer)
        for buf in (view.key(), view.value()):
            require(buf.ndim == 3 and buf.shape[1:] == (2, 256) and buf.is_contiguous()
                    and buf.dtype == torch.bfloat16, "expected BF16 [slots,2,256] KV")
            result.append(buf)
    return result


def install_attention(ctx, q, short_conv, gdn, qsa):
    """Keep physical write slots, but expose only each node's accepted ancestors."""
    tree = ctx.tree
    attn = q.Qwen4ExpAttentionDecoderLayer
    ple = q.Qwen4ExpPLELayer
    topk, extend = attn._compute_qsa_topk_indices, gdn.forward_extend
    prep, finish = q._prepare_ple_batch, q._commit_ple_batch
    conv, fuse = ple._short_conv, short_conv.can_fuse_qwen4_verify_conv
    metadata = qsa._metadata_from_forward_batch

    def physical_bounds(self, forward_batch):
        if not ctx.active or not forward_batch.forward_mode.is_target_verify():
            return metadata(self, forward_batch)
        # Graph replay already bounds row i by P+i+1. Eager QSA instead
        # derives that address bound from RoPE, which is only P+depth here.
        # Restore the logical positions before the model computes embeddings.
        previous = forward_batch.positions
        require(previous.numel() == WIDTH, "unexpected eager QSA shape")
        try:
            forward_batch.positions = (previous.flatten()[:1]+tree.nodes).to(previous.dtype)
            return metadata(self, forward_batch)
        finally:
            forward_batch.positions = previous

    def indices(self, hidden_states, positions, forward_batch):
        if not ctx.active or not forward_batch.forward_mode.is_target_verify():
            return topk(self, hidden_states, positions, forward_batch)
        require(hidden_states.shape[0] == WIDTH and self.indexer.token_topk == BUDGET
                and self.indexer.compress_ratio == 4 and self.indexer.block_topk == 512,
                "unsupported QSA budget or graph shape")
        # Every compressed group fits the budget, including the partial tail.
        # No indexer key written here will be needed later in this request.
        return tree.slots

    def recurrent(self, layer, forward_batch, *args, **kwargs):
        if not ctx.active or not forward_batch.forward_mode.is_target_verify():
            return extend(self, layer, forward_batch, *args, **kwargs)
        state = self.state_layer_cache(layer.layer_id)
        windows = state.intermediate_conv_window[0]
        require(state.intermediate_ssm is not None and state.intermediate_ssm.dtype == torch.float32
                and state.intermediate_ssm_u is None and state.replayssm_d is None
                and state.replayssm_rawv is None and windows.is_contiguous()
                and windows.shape[1] == WIDTH and forward_batch.spec_info.draft_token_num == WIDTH,
                "tree needs FP32 GDN snapshots and independent dense convolution windows")
        meta = self.forward_metadata
        old = meta.retrieve_next_token, meta.retrieve_next_sibling, meta.retrieve_parent_token
        strided = self._use_strided_target_verify_qkv
        try:
            meta.retrieve_next_token = tree.child
            meta.retrieve_next_sibling = tree.sibling
            meta.retrieve_parent_token = tree.actual_parents
            self._use_strided_target_verify_qkv = self.kernel_dispatcher.target_verify_supports_strided_qkv(
                tree.actual_parents)
            return extend(self, layer, forward_batch, *args, **kwargs)
        finally:
            meta.retrieve_next_token, meta.retrieve_next_sibling, meta.retrieve_parent_token = old
            self._use_strided_target_verify_qkv = strided

    def prepare(input_ids, forward_batch, **kwargs):
        batch = prep(input_ids, forward_batch, **kwargs)
        if ctx.active and batch is not None and batch.mode.is_target_verify():
            require(batch.processed_tokens == WIDTH and batch.tokens_per_seq == WIDTH,
                    "tree requires a single unpadded PLE row")
            windows = tree.ngrams(batch.ngram_context)
            q.get_req_to_token_pool().ple_window_cache = (batch, windows, None)
        return batch

    def commit(batch, forward_batch):
        if not ctx.active or batch is None or not batch.mode.is_target_verify():
            return finish(batch, forward_batch)
        cached, windows, _ = q.get_req_to_token_pool().ple_window_cache
        require(cached is batch, "lost PLE tree history")
        history = torch.where(batch.valid_tokens[:, None], windows[:, 1:], batch.ngram_eos_token_id)
        ngram = q.get_token_to_kv_pool().layer_router.part_view(q.NGRAM_PART)
        ngram.set_intermediate_context(history[None].to(batch.ngram_context.dtype),
                                       batch.intermediate_state_indices)

    def convolution(self, x, forward_batch, batch):
        if not ctx.active or not batch.mode.is_target_verify():
            return conv(self, x, forward_batch, batch)
        require(self.short_conv_dilation == 3 and self.short_conv_state_len == 9,
                "expected the Qwen4 dilation-three PLE convolution")
        view = q.get_token_to_kv_pool().layer_router.read(self.layer_id, q.SHORT_CONV_PART)
        old = view.view.layer_cache(view.view_layer_id)
        scratch = view.view.layer_intermediate_cache(view.view_layer_id)
        filtered, histories = tree.convolution(x, self.conv1d.weight, old.index_select(0, batch.state_indices))
        masked = torch.where(batch.valid_tokens[:, None, None], histories, 0).to(scratch.dtype)
        if batch.intermediate_state_indices is None:
            scratch[0, :WIDTH].copy_(masked)
        else:
            scratch[:, :WIDTH].index_copy_(0, batch.intermediate_state_indices.long(), masked[None])
        return filtered

    def allow_fusion(*args, **kwargs):
        return not ctx.active and fuse(*args, **kwargs)

    attn._compute_qsa_topk_indices = indices
    qsa._metadata_from_forward_batch = physical_bounds
    gdn.forward_extend = recurrent
    q._prepare_ple_batch, q._commit_ple_batch = prepare, commit
    ple._short_conv = convolution
    short_conv.can_fuse_qwen4_verify_conv = allow_fusion


def install_worker(worker, module, policy, commit_steps):
    require(type(worker) is module.DFlashWorkerV2 and worker.block_size == WIDTH
            and worker.selector is not None and worker.selector.top_k == K
            and not worker.draft_model.shift_label and worker._fused_select is None
            and worker._runtime is None and worker._verify_planner is None
            and worker._draft_sampler is None and module.SIMULATE_ACC_LEN <= 0
            and not module.get_parallel().attn_dp_enabled,
            "requires the pinned unbound single-request DFlash2 worker before graph capture")
    ctx = Session(worker.device, policy)
    tree = ctx.tree
    forward = worker.forward_batch_generation
    dump = worker.dump_info_records
    eager = worker._propose_selector_block
    prep = module.DFlashVerifyInput.prepare_for_verify
    accept = worker._accept_block
    update = worker._update_target_mamba_state_after_verify
    append = worker._append_target_hidden_decode
    runner = worker.target_worker.model_runner

    class TreeSampler(module._SelectorDraftSampler):
        def __call__(self, hidden_states, input_ids, req_pool_indices):
            require(hidden_states.shape[0] == WIDTH and ctx.active, "unexpected draft graph")
            ids, scores = module._selector_lattice(
                self.draft_model, hidden_states.view(1, WIDTH, -1), input_ids.reshape(-1)[:1])
            self.out[:WIDTH-1].copy_(tree.propose(ids, scores))

    def propose(**kw):
        if not ctx.active:
            return eager(**kw)
        require(kw["bs"] == 1 and kw["sampling_info"].facts.all_greedy,
                "non-greedy tree fallback")
        if worker.draft_model.lm_head is None:
            worker.draft_model.lm_head = kw["lm_head"]
        ids, scores = module._selector_lattice(
            worker.draft_model, kw["draft_logits_output"].hidden_states.view(1, WIDTH, -1),
            kw["anchor_token_ids"])
        ctx.eager += 1
        return tree.propose(ids, scores).view(1, WIDTH-1)

    def prepare(self, batch, target_worker, **kwargs):
        if not ctx.active or batch.forward_mode.is_idle():
            return prep(self, batch, target_worker, **kwargs)
        require(self.positions.numel() == WIDTH and self.draft_token_num == WIDTH,
                "unexpected tree verification stride")
        ctx.prefix = self.positions.reshape(-1)[:1]
        # Keep the original positions intact for the linear *draft* KV append.
        self.positions = (ctx.prefix + tree.depth).to(self.positions.dtype)
        tree.visible(ctx.prefix)
        tree.actual_parents.fill_(-1)
        fb, graph = prep(self, batch, target_worker, **kwargs)
        ctx.locations = fb.out_cache_loc.reshape(-1)
        ctx.eager_target += int(not graph)
        return fb, graph

    def choose(**kw):
        if not ctx.active:
            return accept(**kw)
        require(kw["bs"] == 1 and kw.get("sparse_support") is None
                and kw.get("cutoff_verify_lens") is None and ctx.locations is not None,
                "expected full-width greedy tree verification")
        target = kw.get("target_predict")
        if target is None:
            target = kw["next_token_logits"].argmax(-1)
        choice = ctx.choice = tree.choose(kw["candidates"], target)
        depth = choice.depth.int()
        length = depth + 1
        prefix = kw["prefix_lens"]
        return module.BlockAccept(tokens=choice.tokens, num_correct_drafts=depth,
                                  accept_lens=length, bonus_tokens=choice.bonus,
                                  new_seq_lens=prefix+length.to(prefix.dtype), cap_trim_lens=None)

    def recurrent_commit(**kw):
        if not ctx.active:
            return update(**kw)
        require(ctx.choice is not None and not ctx.committed, "invalid tree commit order")
        batch, length = kw["batch"], kw["commit_lens"]
        last, track = ctx.choice.endpoint, None
        if batch.mamba_track_indices is not None:
            last, track = commit_steps(batch=batch, accept_index=ctx.choice.path.view(1, WIDTH).int(),
                                       accept_lens=length, draft_token_num=WIDTH)
        runner.attn_backend.update_mamba_state_after_mtp_verify(
            last_correct_step_indices=last, mamba_track_indices=batch.mamba_track_indices,
            mamba_steps_to_track=track, model=runner.model, req_pool_indices=batch.req_pool_indices[:1])
        if ctx.buffers is None:
            ctx.buffers = target_buffers(runner.token_to_kv_pool)
        compact(ctx.buffers, ctx.locations, ctx.choice)
        ctx.committed = True

    def features(**kw):
        if ctx.active:
            require(ctx.committed and not ctx.appended and kw["target_hidden"].shape[0] == WIDTH,
                    "tree features are out of order")
            kw["target_hidden"] = kw["target_hidden"].index_select(0, ctx.choice.path)
            ctx.appended = True
        return append(**kw)

    def dispatch(batch, *args, **kwargs):
        if batch.forward_mode.is_idle():
            return forward(batch, *args, **kwargs)
        facts = batch.sampling_info.facts
        require(len(batch.reqs) == 1 and facts.all_greedy and not any(
            getattr(facts, k) for k in ("grammar", "watermark", "penalties", "logit_bias",
                                        "custom_logit_processor"))
                and not batch.return_logprob and batch.hisparse_coordinator is None
                and worker._need_mamba_verify_commit,
                "tree requires plain single-request greedy Qwen4 verification")
        req, = batch.reqs
        prefill = batch.forward_mode.is_extend() or batch.is_extend_in_batch
        if prefill:
            p = batch.input_ids.numel()
            require(list(batch.prefix_lens) == [0] and list(batch.extend_lens) == [p]
                    and not getattr(req, "multimodal_inputs", None),
                    "expected full uncached text prefill")
            ctx.begin(req.rid, p, req.sampling_params.max_new_tokens)
        else:
            ctx.start_round(req.rid)
        with (nullcontext() if ctx.active or prefill else linear_eager(runner, worker.draft_model_runner)):
            result = forward(batch, *args, **kwargs)
        if not prefill:
            ctx.record(result)
        return result

    def info():
        return {**(dump() or {}), "tree": ctx.snapshot()}

    worker._selector_sampler_cls = TreeSampler
    worker._propose_selector_block = propose
    module.DFlashVerifyInput.prepare_for_verify = prepare
    worker._accept_block = choose
    worker._update_target_mamba_state_after_verify = recurrent_commit
    worker._append_target_hidden_decode = features
    worker.forward_batch_generation = dispatch
    worker.dump_info_records = info
    return ctx


def tree_scheduler(policy, *args, **kwargs):
    from sglang.srt.managers import scheduler
    from sglang.srt.mem_cache import memory_pool, kv_cache_configurator

    # The linear-chain memory savers alias siblings' convolution history or
    # encode recurrent updates relative to the wrong predecessor.
    memory_pool.conv_window_dedup_enabled = lambda *a, **kw: False
    kv_cache_configurator.KVCacheConfigurator._linear_lossless_verify_enabled = lambda self: False
    initialize = scheduler.Scheduler.maybe_init_draft_worker

    def init(instance):
        initialize(instance)
        from sglang.kernels.ops.mamba import qwen4_short_conv
        from sglang.srt.models import qwen4_exp
        from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend
        from sglang.srt.layers.attention.qwen_sparse_attn_backend import QwenSparseAttnBackend
        from sglang.srt.speculative import dflash_worker_v2
        from sglang.srt.speculative.spec_utils import _verify_commit_step_indices
        ctx = install_worker(instance.draft_worker, dflash_worker_v2, policy, _verify_commit_step_indices)
        install_attention(ctx, qwen4_exp, qwen4_short_conv, GDNAttnBackend, QwenSparseAttnBackend)

    scheduler.Scheduler.maybe_init_draft_worker = init
    return scheduler.run_scheduler_process(*args, **kwargs)


def engine_class(base, policy):
    class TreeEngine(base):
        run_scheduler_process_func = staticmethod(partial(tree_scheduler, policy))
    return TreeEngine
