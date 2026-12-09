"""Graph-compare two Qwen4 HC residual-combine layouts against the original CUDA JIT."""
import argparse
import hashlib
import importlib
import os
from pathlib import Path

from common import atomic_json
from hotpath_gdn import SEED, differences
from hotpath_gemv import choose
from hotpath_probe import capture, module_from, patched_source, sha, timings


def probe(torch, stock, mod, sites, repeats):
    kwargs = dict(device="cuda", dtype=torch.bfloat16)
    y = torch.empty((sites, 8, 2048), **kwargs).normal_()
    r = torch.empty((sites, 8, 8192), **kwargs).normal_()
    n = torch.empty_like(r).normal_()
    w = torch.empty((sites, 4, 8192), **kwargs).normal_(std=8192**-.5)
    args = list(zip(y.unbind(), r.unbind(), n.unbind(), w.unbind()))
    graphs = {}
    for name in ("stock", "branch", "split"):
        impl = stock if name == "stock" else mod
        mod._Q4_COMBINE8 = name if impl is mod else "0"
        mod._Q4_HITS = 0
        graphs[name] = capture(torch, lambda: [impl.hc_combine(*a, 4, 2048) for a in args])
        if impl is mod and not mod._Q4_HITS:
            raise RuntimeError(f"unexpected combine fallback on {name}")
    checks, failures = [], {}
    for scale in (0., 1., .125, 8., 64., 1.):
        y.normal_()
        r.normal_()
        n.normal_()
        w.normal_().mul_(scale * 8192**-.5)
        row = {}
        for name, (graph, outs) in graphs.items():
            graph.replay()
            values = torch.stack(outs)
            graph.replay()
            if differences(torch, values, torch.stack(outs)):
                raise ValueError(f"repeat mismatch in {name}")
            if name == "stock":
                ref = values
                if not scale:
                    expected = (r.float().view(sites, 8, 4, 2048) + y.float().unsqueeze(2)).bfloat16()
                    if not torch.equal(ref, expected.flatten(2)):
                        raise ValueError("zero injection weights should yield residual + output")
            else:
                row[name] = differences(torch, ref, values)
                if row[name]:
                    failures[name] = True
        checks.append(dict(scale=scale, diff=row))
    timing = timings(torch, graphs, repeats, sites)
    return dict(checks=checks, timing=timing, selected=choose(timing, failures),
                scope="Synthetic BF16 HC combine only, H=2048, HC=4, rows=8. "
                      "The separate low-rank HC mix and following RMSNorm are unchanged.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sites", type=int, default=80)
    p.add_argument("--repeats", type=int, default=40)
    a = p.parse_args()
    if not 1 <= a.sites <= 512 or a.repeats <= 0:
        p.error("invalid sites or repeats")
    os.environ["SGLANG_Q4_HOTPATH_COMBINE8"] = "0"
    import torch
    from sglang.kernels.jit.utils.compile.paths import KERNEL_PATH
    if not torch.cuda.is_available() or torch.version.hip or torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("NVIDIA SM120 required")
    torch.manual_seed(SEED)
    stock = importlib.import_module("sglang.kernels.ops.elementwise.hc_combine")
    original = Path(stock.__file__).resolve()
    with patched_source("combine8", original) as (path, manifest):
        if path == original:
            raise RuntimeError("run the probe against the unmodified eval engine")
        mod = module_from(path, "combine8")
        header = mod._q4_header((KERNEL_PATH / "csrc/elementwise/hc_combine.cuh").read_bytes())
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.inference_mode():
            result = probe(torch, stock, mod, a.sites, a.repeats)
        stream.synchronize()
    result.update(manifest=manifest, seed=SEED, script_sha256=sha(Path(__file__)), sites=a.sites,
                  repeats=a.repeats, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  cuda=torch.version.cuda, header_sha256=hashlib.sha256(header.encode()).hexdigest())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(a.out, result)
    print({k: round(v["median_us"], 3) for k, v in result["timing"].items()})
    print("bitwise failures", {k: sum(bool(c["diff"][k]) for c in result["checks"])
                               for k in ("branch", "split")})
    print("selected", result["selected"])


if __name__ == "__main__":
    main()
