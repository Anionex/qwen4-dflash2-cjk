"""Exercise the pinned QSA fused gather at width 8 without loading any weights."""
import argparse
import hashlib
import json
from pathlib import Path
import random

from common import ROOT, atomic_json

W, H, D, CAP, PAGE = 8, 2, 256, 32768, 64
BLOCKS, RATIO = 512, 4
TOP = BLOCKS * RATIO + RATIO - 1
STRIDE = (TOP + PAGE - 1) // PAGE * PAGE
# First advance by every possible commit length, overwriting the rejected suffix.
PREFIXES = (0, 1, 3, 6, 10, 15, 21, 28, 36, 57, 60, 63, 64, 65, 127, 511, 1023,
            2040, 2041, 2044, 2047, 2048, 2049, 2063, 4094, 8193, 16381, CAP-W)


def blocks(prefix, variant=0):
    """A realistic short row, or a shuffled long selection including recent keys."""
    if not 0 <= prefix <= CAP - W:
        raise ValueError("prefix outside the probe context")
    rng = random.Random(20261209 + prefix + CAP * variant)
    result = []
    for row in range(W):
        complete = (prefix + row + 1) // RATIO
        if complete <= BLOCKS:
            ids = list(range(complete))
        else:
            # Alternate between selecting and omitting the most recent groups.
            ids = rng.sample(range(complete - 2), BLOCKS - 2)
            chosen = set(ids)
            available = [x for x in range(complete) if x not in chosen]
            ids.extend([complete - 2, complete - 1] if row % 2 else available[:2])
            rng.shuffle(ids)
        result.append(ids + [-1]*(BLOCKS - len(ids)))
    return result


def expected_positions(ids, length):
    values = [i * RATIO + j for i in ids if i >= 0 for j in range(RATIO)]
    return values + list(range(length // RATIO * RATIO, length))


def check_sources(modules):
    spec = json.loads((ROOT / "patches/sglang-hotpath-qsa8.json").read_bytes())
    expected = spec["dependencies"]
    observed = {}
    for module in modules:
        f = Path(module.__file__)
        name = "python/sglang/srt/layers/attention/qsa/" + f.name
        observed[name] = hashlib.sha256(f.read_bytes()).hexdigest()
    if observed != expected:
        raise ValueError("QSA kernel sources differ from sglang-hotpath-qsa8.json")
    return observed


def probe(repeats, attention):
    import torch
    from sglang.srt.layers.attention.qsa import fused_kv, kernel, sparse_attn

    if not torch.cuda.is_available() or torch.version.hip:
        raise RuntimeError("NVIDIA CUDA required")
    sources = check_sources((fused_kv, kernel, sparse_attn))
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(20261209)
    dtype = torch.bfloat16
    i32 = dict(dtype=torch.int32, device=device)
    float_args = dict(dtype=dtype, device=device)
    pages = STRIDE // PAGE
    cu = torch.arange(W+1, **i32) * STRIDE
    tables = torch.arange(W*pages, **i32).view(W, pages)
    req = torch.full((W,), 1, **i32)
    mapping = torch.empty((3, CAP), **i32)
    for i in range(3):
        page_ids = torch.randperm(CAP // PAGE, **i32) + 1
        mapping[i].copy_((page_ids[:, None]*PAGE + torch.arange(PAGE, **i32)).flatten())
    pos = torch.arange(W, **i32)
    lengths = pos + 1
    loc = torch.empty(W, dtype=torch.long, device=device)
    index = torch.empty((W, BLOCKS), **i32)
    qkv = torch.randn(W, 16+2*H, D, **float_args)
    q, nk, nv = qkv.split((16, H, H), 1)
    pools = [torch.randn(CAP+PAGE, H, D, **float_args) for _ in range(2)]
    fused_pools = [p.clone() for p in pools]
    packed = [torch.empty(W*STRIDE, H, D, **float_args) for _ in range(2)]
    fused_packed = [torch.empty_like(p) for p in packed]
    counts, fused_counts = torch.empty(W, **i32), torch.empty(W, **i32)
    if attention:
        from flashinfer.decode import trtllm_batch_decode_with_kv_cache
        from flashinfer.utils import get_trtllm_gen_multi_ctas_kv_counter_bytes
        workspace = torch.zeros(128*1024*1024, device=device, dtype=torch.uint8)
        size = get_trtllm_gen_multi_ctas_kv_counter_bytes(
            W, 16, torch.cuda.get_device_properties(device).multi_processor_count)
        counters = torch.zeros(size, device=device, dtype=torch.uint8)

    def attend(cache, valid):
        if not attention:
            return None
        kv = tuple(x.view(-1, PAGE, H, D).permute(0, 2, 1, 3) for x in cache)
        return trtllm_batch_decode_with_kv_cache(
            query=q.contiguous(), kv_cache=kv, workspace_buffer=workspace, block_tables=tables,
            seq_lens=valid, max_seq_len=STRIDE, bmm1_scale=D**-0.5, bmm2_scale=1.,
            multi_ctas_kv_counter_buffer=counters)

    def reference():
        for cache, new in zip(pools, (nk, nv)):
            cache.index_copy_(0, loc, new)
        tokens = kernel.expand_qsa_block_indices(index, pos, lengths, RATIO, BLOCKS*RATIO)
        sparse_attn.qwen_sparse_valid_counts_triton(lengths, tokens, counts, W, TOP)
        sparse_attn.qwen_sparse_kv_extraction_compact_triton(
            *pools, mapping, req, tokens, lengths, cu, *packed, W, TOP, zero_fill_cols=STRIDE)
        return attend(packed, counts)

    def candidate():
        fused_kv.fused_kv_prepare(*fused_pools, nk, nv, loc, mapping, req, index, lengths, fused_counts,
                                  *fused_packed, W, compress_ratio=RATIO, query_positions=pos,
                                  chain_positions=True, visible_page_size=PAGE)
        return attend(fused_packed, fused_counts)

    def refresh(prefix, variant):
        ids = blocks(prefix, variant)
        request = 1 if prefix < 57 or variant % 2 else 2
        req.fill_(request)
        qkv.normal_()
        pos.copy_(torch.arange(prefix, prefix+W, **i32))
        lengths.copy_(pos+1)
        loc.copy_(mapping[request, prefix:prefix+W])
        index.copy_(torch.tensor(ids, **i32))
        for buf in fused_packed:
            buf.fill_(float("nan"))  # stale pages must be invisible to the consumer
        return [len(expected_positions(r, prefix+i+1)) for i, r in enumerate(ids)]

    def capture(fn):
        for _ in range(3):
            fn()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = fn()
        return graph, result

    def timed(graph):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(repeats):
            graph.replay()
        end.record()
        end.synchronize()
        return 1000 * start.elapsed_time(end) / repeats

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    cases = []
    with torch.cuda.stream(stream):
        refresh(127, 0)
        baseline, out = capture(reference)
        fused, new_out = capture(candidate)
        for i, prefix in enumerate(PREFIXES):
            expected = refresh(prefix, i+1)
            baseline.replay()
            fused.replay()
            if counts.tolist() != expected or not torch.equal(counts, fused_counts):
                raise ValueError(f"valid counts differ at prefix {prefix}")
            for j, (pool, new_pool) in enumerate(zip(pools, fused_pools)):
                if not torch.equal(pool, new_pool):
                    raise ValueError(f"persistent KV plane {j} differs at prefix {prefix}")
            visible = (counts + PAGE - 1) // PAGE * PAGE
            mask = torch.arange(STRIDE, **i32)[None, :] < visible[:, None]
            for j, (p, f) in enumerate(zip(packed, fused_packed)):
                if not torch.equal(p[mask.flatten()], f[mask.flatten()]):
                    raise ValueError(f"visible KV or last-page padding differs at prefix {prefix}, plane {j}")
            if attention and (not torch.isfinite(out).all().item() or not torch.equal(out, new_out)):
                raise ValueError(f"TRT-LLM attention differs at prefix {prefix}")
            row = dict(prefix=prefix, visible=expected)
            if prefix in (127, 1023, 2047, 4094, CAP-W):
                row.update(reference_us=timed(baseline), fused_us=timed(fused))
            cases.append(row)
    stream.synchronize()
    return dict(sources=sources, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                cuda=torch.version.cuda, compute=list(torch.cuda.get_device_capability()), width=W,
                graph_replay=True, repeats=repeats, attention=attention, cases=cases,
                checks="Exact cache, counts, all visible pages including padding, and optional TRT-LLM output.",
                timing="CUDA event microbenchmark. Baseline stores use two index_copy_ operations.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--repeats", type=int, default=100)
    p.add_argument("--skip-attention", action="store_true", help="Only isolate the KV preparation kernels")
    a = p.parse_args()
    if a.repeats < 1:
        p.error("need at least one timing iteration")
    result = probe(a.repeats, not a.skip_attention)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(a.out, result)
    print(f"matched {len(result['cases'])} CUDA graph replays, attention={result['attention']}")
    for row in result["cases"]:
        if "fused_us" in row:
            print(row)


if __name__ == "__main__":
    main()
