"""Optional short-tree QSA page sharing. The long graph stays on stock QSA.

Run --probe-pages OUTPUT.json first for an isolated CUDA graph differential
test, or pass the normal branch_dual.py validation arguments.
"""
import argparse
from functools import partial
import json
from pathlib import Path
from unittest.mock import patch

import torch

import bench
import branch_dual as dual
import branch_engine as engine
from branch_runtime import WIDTH, require
from branch_tree import Tree


PAGE, PAGES, HEADS, DIM = 64, 33, 2, 256
STRIDE = PAGE * PAGES
PREFIXES = (1, 7, 56, 57, 60, 63, 64, 65, 127, 320, 511, 1023, 1536, 1983, 2040)


def launch(t, table, kc, vc, k, v, loc, mapping, req, lengths, counts, pk, pv):
    from branch_pages_kernel import pack
    require(all(b.ndim == 3 and b.shape[1:] == (HEADS, DIM) and b.is_contiguous()
                and b.dtype == torch.bfloat16 for b in (kc, vc, pk, pv))
            and all(s.shape == (WIDTH, HEADS, DIM) and s.stride()[1:] == (DIM, 1)
                    and s.dtype == torch.bfloat16 for s in (k, v))
            and all(s.numel() == WIDTH and s.is_contiguous() for s in (loc, req, lengths, counts))
            and table.shape == (WIDTH, PAGES) and table.is_contiguous() and mapping.stride(1) == 1
            and pk.shape[0] == pv.shape[0] == WIDTH*STRIDE, "unsupported QSA page layout")
    block = 16
    pack[(3072//block + WIDTH, HEADS)](
        kc, vc, k, v, loc, mapping, req, lengths, t.depth, t.paths, counts, table, pk, pv,
        mapping.stride(0), k.stride(0), v.stride(0), block, num_warps=4)


def attach(ctx, module):
    """Keep the original TRT-LLM invocation, scratch allocator and model weights."""
    target = module.QwenSparseAttnBackend
    ordinary = target._try_fused_kv_attention
    decode = module._resolve_trtllm_sparse_decode()
    require(decode is not None and module._TRTLLM_SPARSE_PAGE_SIZE == PAGE,
            "requires the pinned SM120/SM100 paged TRT-LLM path")
    table = torch.empty((WIDTH, PAGES), device=ctx.tree.nodes.device, dtype=torch.int32)
    ctx.page_layers = set()

    def shared(self, q, k, v, layer, forward_batch, indices):
        if not ctx.active or not forward_batch.forward_mode.is_target_verify():
            return ordinary(self, q, k, v, layer, forward_batch, indices)
        require(self._fused_kv_pool_eligible and q.is_cuda and q.dtype == torch.bfloat16
                and layer.tp_q_head_num == 16 and layer.head_dim == DIM
                and indices.shape == (WIDTH, 2051) and not self._uses_block_indices(indices)
                and forward_batch.req_pool_indices.numel() == 1 and self._kv_shard_pool is None,
                "unexpected QSA tree geometry")
        metadata = self._resolve_metadata(forward_batch)
        view = self.token_to_kv_pool.layer_router.read(layer.layer_id)
        original_tables = self._get_trtllm_sparse_tables

        def tables(batch, pages_per_row, page, device):
            require((batch, pages_per_row, page) == (WIDTH, PAGES, PAGE), "changed QSA table shape")
            cu, _ = original_tables(batch, pages_per_row, page, device)
            return cu, table

        def prepare(kc, vc, nk, nv, loc, mapping, req, columns, lengths, counts, pk, pv, width,
                    *, compress_ratio, chain_positions, query_positions, visible_page_size):
            require(width == WIDTH and columns is indices and compress_ratio == 1
                    and visible_page_size == PAGE, "expected the explicit tree query layout")
            launch(ctx.tree, table, kc, vc, nk, nv, loc, mapping, req, lengths, counts, pk, pv)
            ctx.page_layers.add(layer.layer_id)

        # Only the current capture invokes these Python callbacks. Later
        # replays use fixed-address device tensors and the native decoder.
        with (patch.object(self, "_get_trtllm_sparse_tables", tables),
              patch.object(module, "fused_kv_prepare", prepare)):
            return self._forward_trtllm_sparse(
                q.reshape(WIDTH, 16, DIM), view.key(), view.value(), layer, forward_batch,
                metadata, indices, decode,
                new_kv=(k.reshape(WIDTH, HEADS, DIM), v.reshape(WIDTH, HEADS, DIM),
                        forward_batch.out_cache_loc, WIDTH))

    target._try_fused_kv_attention = shared


def scheduler(policy, *args, **kwargs):
    original = engine.install_attention
    capture = dual.capture_linear

    def install(ctx, *deps):
        from sglang.srt.layers.attention import qwen_sparse_attn_backend
        original(ctx, *deps)
        attach(ctx, qwen_sparse_attn_backend)

    def checked(worker, ctx, graph_type):
        require(sorted(ctx.page_layers) == list(range(3, 40, 4)), "missing tree QSA captures")
        capture(worker, ctx, graph_type)

    with (patch.object(engine, "install_attention", install), patch.object(dual, "capture_linear", checked)):
        return dual.scheduler(policy, *args, **kwargs)


def engine_class(base, policy):
    class PageEngine(base):
        run_scheduler_process_func = staticmethod(partial(scheduler, policy))
    return PageEngine


def probe(repeats):
    """Compare live-page bytes and the actual paged decoder across graph replays."""
    from flashinfer.decode import trtllm_batch_decode_with_kv_cache
    from flashinfer.utils import get_trtllm_gen_multi_ctas_kv_counter_bytes
    from sglang.srt.layers.attention.qsa import sparse_attn
    from hotpath_probe import capture, timings
    require(torch.cuda.get_device_capability() in ((10, 0), (12, 0)), "SM100 or SM120 required")
    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=device).manual_seed(20261209)
    bf = dict(dtype=torch.bfloat16, device=device)
    ix = dict(dtype=torch.int32, device=device)
    tree = Tree(device)
    ids = torch.arange(112, device=device).view(1, 7, 16)
    scores = torch.zeros((1, 7, 16, 16), device=device)
    # Random physical slots and changing requests expose stale-state bugs.
    mapping = torch.stack([torch.randperm(2048, generator=gen, **ix)+1 for _ in range(3)])
    req = torch.ones(WIDTH, **ix)
    lengths = torch.arange(1, WIDTH+1, **ix)
    loc = torch.empty(WIDTH, device=device, dtype=torch.long)
    qkv = torch.empty(WIDTH, 20, DIM, **bf)
    q, k, v = qkv.split((16, 2, 2), dim=1)
    stores = [torch.randn(2049, HEADS, DIM, generator=gen, **bf) for _ in range(2)]
    packed = [torch.empty(WIDTH*STRIDE, HEADS, DIM, **bf) for _ in range(2)]
    tables = torch.arange(WIDTH*PAGES, **ix).view(WIDTH, PAGES)
    counts = torch.empty(WIDTH, **ix)
    new_stores = [x.clone() for x in stores]
    new_packed = [torch.empty_like(x) for x in packed]
    new_tables = torch.empty_like(tables)
    new_counts = torch.empty_like(counts)
    cu = torch.arange(WIDTH+1, **ix)*STRIDE
    workspace = torch.zeros(128*1024*1024, device=device, dtype=torch.uint8)
    size = get_trtllm_gen_multi_ctas_kv_counter_bytes(
        WIDTH, 16, torch.cuda.get_device_properties(device).multi_processor_count)
    counters = torch.zeros(size, device=device, dtype=torch.uint8)

    def attend(pages, indirection, valid):
        pair = tuple(x.view(-1, PAGE, HEADS, DIM).permute(0, 2, 1, 3) for x in pages)
        return trtllm_batch_decode_with_kv_cache(
            query=q.contiguous(), kv_cache=pair, workspace_buffer=workspace,
            block_tables=indirection, seq_lens=valid, max_seq_len=STRIDE,
            bmm1_scale=DIM**-.5, bmm2_scale=1., multi_ctas_kv_counter_buffer=counters)

    def reference():
        for buf, fresh in zip(stores, (k, v)):
            buf.index_copy_(0, loc, fresh)
        sparse_attn.qwen_sparse_valid_counts_triton(lengths, tree.slots, counts, WIDTH, 2051)
        sparse_attn.qwen_sparse_kv_extraction_compact_triton(
            *stores, mapping, req, tree.slots, lengths, cu, *packed, WIDTH, 2051, zero_fill_cols=STRIDE)
        return attend(packed, tables, counts)

    def candidate():
        launch(tree, new_tables, *new_stores, k, v, loc, mapping, req, lengths, new_counts, *new_packed)
        return attend(new_packed, new_tables, new_counts)

    def refresh(p, i):
        req.fill_(1+i%2)
        loc.copy_(mapping[1+i%2, p:p+WIDTH])
        lengths.copy_(torch.arange(p+1, p+WIDTH+1, **ix))
        qkv.normal_(generator=gen)
        if i % 3 == 0:
            scores.zero_()
        elif i % 3 == 1:
            scores.normal_(generator=gen).mul_(3.)
        else:
            scores.zero_()
            scores[..., 0] = 100.
        tree.propose(ids, scores)
        tree.visible(lengths[:1]-1)
        for buf in new_packed:
            buf.fill_(float("nan"))
        new_tables.fill_(-1)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    cases = []
    with torch.cuda.stream(stream):
        refresh(63, 0)
        graphs = dict(stock=capture(torch, reference), shared=capture(torch, candidate))
        for i, prefix in enumerate(PREFIXES):
            refresh(prefix, i)
            for graph, _ in graphs.values():
                graph.replay()
            require(torch.equal(counts, new_counts) and torch.equal(counts, prefix+tree.depth+1),
                    f"valid count mismatch at {prefix}")
            require(all(torch.equal(a, b) for a, b in zip(stores, new_stores)),
                    f"persistent cache mismatch at {prefix}")
            require(bool(((new_tables >= 0) & (new_tables < 48)).all()), "out-of-bounds shared table")
            mask = torch.arange(STRIDE, **ix)[None] < (counts[:, None]+63)//64*64
            for a, b in zip(packed, new_packed):
                reconstructed = b.view(-1, PAGE, HEADS, DIM).index_select(
                    0, new_tables.flatten().long()).reshape_as(a)
                require(torch.equal(a[mask.flatten()], reconstructed[mask.flatten()]),
                        f"visible page mismatch at {prefix}")
            a, b = graphs["stock"][1], graphs["shared"][1]
            require(bool(torch.isfinite(a).all()) and torch.equal(a.view(torch.int16), b.view(torch.int16)),
                    f"attention output mismatch at {prefix}")
            case = dict(prefix=prefix, depth=tree.depth.tolist(), counts=counts.tolist())
            if prefix in (63, 320, 1023, 2040):
                case["timing"] = timings(torch, graphs, repeats, 1)
            cases.append(case)
    stream.synchronize()
    return dict(cases=cases, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                cuda=torch.version.cuda, script_sha256=bench.sha(__file__),
                kernel_sha256=bench.sha(Path(__file__).with_name("branch_pages_kernel.py")),
                timing="Microseconds per captured KV preparation plus TRT-LLM attention, no model weights.",
                checks="All valid pages including zero padding, persistent KV, counts and attention outputs.")


def main(argv=None):
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument("--probe-pages", type=Path)
    p.add_argument("--trials", type=int, default=50)
    opts, rest = p.parse_known_args(argv)
    if opts.probe_pages:
        require(not rest and not opts.probe_pages.exists() and opts.trials > 0,
                "use a new output JSON and positive timing trials")
        result = probe(opts.trials)
        opts.probe_pages.parent.mkdir(exist_ok=True, parents=True)
        bench.atomic_json(opts.probe_pages, result)
        print(json.dumps([r for r in result["cases"] if "timing" in r]), flush=True)
        return
    original = bench.engine_sources

    def sources(*a, **kw):
        return {**original(*a, **kw), "tree/branch_pages.py": bench.sha(__file__),
                "tree/branch_pages_kernel.py": bench.sha(Path(__file__).with_name("branch_pages_kernel.py"))}

    with (patch.object(dual, "engine_class", engine_class), patch.object(bench, "engine_sources", sources)):
        dual.main(rest)


if __name__ == "__main__":
    main()
