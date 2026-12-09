"""CUDA graph microbenchmarks for isolated HC8 and proposal-head patches, with synthetic data."""
import argparse
from contextlib import contextmanager
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

from common import ROOT, atomic_json

PATCHES = ROOT / "patches"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextmanager
def patched_source(name, original):
    """Stage the one changed file. No checkout is modified."""
    patch = PATCHES / f"sglang-hotpath-{name}.patch"
    spec = json.loads(patch.with_suffix(".json").read_bytes())
    [(rel, digests)] = spec["files"].items()
    src = original.parents[len(Path(rel).parts)-1]
    if src/rel != original or sha(patch) != spec["patch_sha256"]:
        raise ValueError("unexpected SGLang module or patch digest")
    if any(sha(src/p) != d for p, d in spec["dependencies"].items()):
        raise ValueError("changed baseline dependencies")
    if sha(original) == digests["after"]:
        yield original, spec
        return
    if sha(original) != digests["before"]:
        raise ValueError(f"unexpected source hash for {rel}")
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp).resolve()
        p = stage/rel
        p.parent.mkdir(parents=True)
        p.write_bytes(original.read_bytes())
        subprocess.run(["git", "apply", "--no-index", "-"], input=patch.read_bytes(), cwd=stage,
                       env=dict(os.environ, GIT_CEILING_DIRECTORIES=str(stage.parent)), check=True)
        if sha(p) != digests["after"]:
            raise ValueError("patched module digest mismatch")
        compile(p.read_bytes(), str(p), "exec")
        yield p, spec


def module_from(path, name):
    spec = importlib.util.spec_from_file_location("_q4_hotpath_probe_" + name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def capture(torch, fn):
    stream = torch.cuda.current_stream()
    for _ in range(3):
        fn()
    stream.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        out = fn()
    g.replay()
    return g, out


def timings(torch, graphs, repeats, sites):
    result = {name: [] for name in graphs}
    names = list(graphs)
    for i in range(6):
        for key in (names if i % 2 == 0 else reversed(names)):
            graph = graphs[key][0]
            first, last = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            first.record()
            for _ in range(repeats):
                graph.replay()
            last.record()
            last.synchronize()
            result[key].append(first.elapsed_time(last)*1000/(repeats*sites))
    return {k: dict(median_us=statistics.median(v), samples_us=v) for k, v in result.items()}


def deviation(torch, a, b):
    if not torch.isfinite(a).all().item() or not torch.isfinite(b).all().item():
        raise ValueError("non-finite synthetic result")
    delta = a.float() - b.float()
    return dict(exact_fraction=(a == b).float().mean().item(), max_abs=delta.abs().max().item(),
                relative_rms=(delta.norm()/b.float().norm().clamp(min=1e-12)).item())


def hc8(torch, mod, a):
    """Rotate through >128 MiB of BF16 weights by default to avoid a cache-only test."""
    def matrices(n, m, scale):
        return torch.empty((a.sites, n, m), device="cuda", dtype=torch.bfloat16).normal_(std=scale)
    x = matrices(8, 8192, 1.)
    down = matrices(256, 8192, 8192**-0.5)
    up = matrices(8192, 256, 256**-0.5)
    args = list(zip(x.unbind(), down.unbind(), up.unbind()))
    graphs = {"stock": capture(torch, lambda: [mod.fused_hc_mix(*v, 4, 2048) for v in args])}
    for tile in (8, 16, 32):
        graphs[str(tile)] = capture(torch, lambda: [mod._q4_hc8_mix(*v, tile) for v in args])
    checks = []
    for scale in (0., .5, 1., 2.):
        x.normal_().mul_(scale)
        snapshot = {}
        for key, (graph, out) in graphs.items():
            graph.replay()
            snapshot[key] = torch.stack(out)
            graph.replay()
            if key != "stock" and not torch.equal(snapshot[key], torch.stack(out)):
                raise ValueError("HC8 split reduction changed on identical graph replay")
        # Independent FP32 products, matching the BF16 cast between projections.
        hidden = torch.bmm(x.float(), down.float().transpose(1, 2)) * .25
        act = torch.nn.functional.silu(hidden).bfloat16()
        gate = torch.bmm(act.float(), up.float().transpose(1, 2)).sigmoid()
        ref = (gate*x.float()).reshape(a.sites, 8, 4, 2048).mean(2).bfloat16()
        stock = snapshot["stock"]
        check = dict(scale=scale, stock_repeat=deviation(torch, torch.stack(graphs["stock"][1]), stock),
                     vs_fp32={k: deviation(torch, v, ref) for k, v in snapshot.items()},
                     vs_stock={k: deviation(torch, v, stock) for k, v in snapshot.items() if k != "stock"})
        if not scale and any(v.count_nonzero().item() for v in snapshot.values()):
            raise ValueError("zero input leaked nonzero values")
        checks.append(check)
    x.normal_()
    return dict(sites=a.sites, shapes=[[8, 8192], [256, 8192], [8192, 256]], numeric=checks,
                timing=timings(torch, graphs, a.repeats, a.sites),
                scope="Synthetic HC mix only. The split reduction changes FP32 addition order.")


def head(torch, mod, a):
    w = torch.empty(248320, 2048, device="cuda", dtype=torch.bfloat16).normal_(std=2048**-0.5)
    x = torch.randn(7, 2048, device="cuda", dtype=torch.bfloat16)
    tokens, sub = mod._q4_proposal_rows(w)
    if not torch.equal(sub.weight, w.index_select(0, tokens)):
        raise ValueError("proposal weights changed")

    def run(weight, remap):
        logits = x @ weight.T
        values, ids = mod.radix_topk(logits, 16)
        if remap:
            ids = tokens.index_select(0, ids.reshape(-1).long()).view_as(ids)
        return logits, values, ids.long()

    graphs = {"stock": capture(torch, lambda: run(w, False)),
              "short": capture(torch, lambda: run(sub.weight, True))}
    checks = []
    for _ in range(4):
        x.normal_()
        for graph, _out in graphs.values():
            graph.replay()
        full, _, _ = graphs["stock"][1]
        local, values, ids = graphs["short"][1]
        loc = torch.searchsorted(tokens, ids)
        if not torch.equal(tokens[loc], ids) or not torch.equal(local.gather(1, loc), values):
            raise ValueError("local to global proposal ID remap failed")
        checks.append(deviation(torch, local, full.index_select(1, tokens)))
    return dict(rows=tokens.numel(), file_sha256=sha(a.vocab), numeric=checks,
                timing=timings(torch, graphs, a.repeats, 1),
                scope="Synthetic BF16 matmul and original top-16 only. The proposal support changes.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=("hc8", "head"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--vocab", type=Path, default=PATCHES / "sglang-hotpath-vocab65536.json")
    p.add_argument("--sites", type=int, default=24)
    p.add_argument("--repeats", type=int, default=40)
    a = p.parse_args()
    if not 1 <= a.sites <= 81 or a.repeats <= 0:
        p.error("expected 1–81 sites and positive repeats")
    os.environ["SGLANG_Q4_HOTPATH_HC8"] = "0"  # compare stock dispatch against explicit calls
    if a.kind == "head":
        os.environ["SGLANG_Q4_HOTPATH_VOCAB"] = str(a.vocab)
        os.environ["SGLANG_Q4_HOTPATH_VOCAB_SHA256"] = sha(a.vocab)
    import torch
    if not torch.cuda.is_available() or torch.version.hip:
        raise RuntimeError("NVIDIA CUDA required")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(20261209)
    path = ("sglang.kernels.ops.gemm.hc_mix" if a.kind == "hc8" else
            "sglang.srt.speculative.dflash_candidate_topk")
    original = Path(importlib.import_module(path).__file__).resolve()
    with patched_source(a.kind, original) as (file, manifest):
        module = module_from(file, a.kind)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.inference_mode():
            stats = (hc8 if a.kind == "hc8" else head)(torch, module, a)
        stream.synchronize()
    result = dict(variant=a.kind, manifest=manifest, repeats=a.repeats, seed=20261209,
                  gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda,
                  compute=list(torch.cuda.get_device_capability()), **stats)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(a.out, result)
    print({k: v["median_us"] for k, v in stats["timing"].items()})
    print(stats["numeric"][-1])


if __name__ == "__main__":
    main()
