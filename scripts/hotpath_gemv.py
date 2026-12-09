"""Tune only the fixed eight-row BF16 SM120 projections. No target model is loaded."""
import argparse
import importlib
import math
import os
from pathlib import Path

from common import atomic_json
from hotpath_gdn import SEED, differences
from hotpath_probe import capture, module_from, patched_source, sha, timings


SHAPES = ("2048x4096", "9216x2048", "12288x2048", "2048x512", "2048x6144",
          "2560x2048", "2048x2048", "8192x2048")


def choose(table, failures):
    """A conservative microbenchmark filter, not an end-to-end significance test."""
    ref = table["stock"]
    eligible = ["stock"]
    for key, stat in table.items():
        if key == "stock" or key in failures:
            continue
        a, b = stat["samples_us"], ref["samples_us"]
        if (len(a) == len(b) == 6 and sum(x < y for x, y in zip(a, b)) >= 5
                and stat["median_us"] <= .97 * ref["median_us"]):
            eligible.append(key)
    return min(eligible, key=lambda k: table[k]["median_us"])


def run_shape(torch, stock, mod, shape, mib, repeats):
    from triton.runtime.errors import OutOfResources
    n, k = map(int, shape.split("x"))
    sites = math.ceil((mib << 20) / (2 * n * k))
    kwargs = dict(device="cuda", dtype=torch.bfloat16)
    x = torch.empty((sites, 8, k), **kwargs).normal_()
    w = torch.empty((sites, n, k), **kwargs).normal_(std=k**-.5)
    args = list(zip(x.unbind(), w.unbind()))
    graphs = {"stock": capture(torch, lambda: [stock.sm12x_bf16_gemv(*arg) for arg in args])}
    configs = {"x".join(map(str, c)): c for c in sorted(mod._Q4_CONFIGS)}
    failures = {}
    for key, config in configs.items():
        mod._Q4_GEMV8 = mod._q4_plan(f"{shape}={key}")
        mod._Q4_HITS.clear()
        try:
            # Compile ahead of capture, including a diagnostic FP32 output
            # so BF16 rounding cannot hide a changed accumulation order.
            tmp = torch.empty((8, n), device="cuda", dtype=torch.float32)
            mod._q4_gemv8(*args[0], tmp, config)
            graphs[key] = capture(torch, lambda: [mod.sm12x_bf16_gemv(*arg) for arg in args])
        except OutOfResources as exc:
            failures[key] = {"compile": str(exc)}
            continue
        if mod._Q4_HITS != {(n, k)}:
            raise RuntimeError(f"unexpected GEMV fallback on {shape}/{key}")
    for scale in (1., .125, 8., 0., 1.):
        x.normal_().mul_(scale)
        for name, (graph, outputs) in graphs.items():
            graph.replay()
            if name == "stock":
                ref = torch.stack(outputs)
                ref32 = [stock.sm12x_bf16_gemv(*args[j], out_dtype=torch.float32)
                         for j in (0, -1)]
                continue
            if name in failures:
                continue
            delta = differences(torch, ref, torch.stack(outputs))
            if delta:
                failures[name] = dict(scale=scale, bf16=delta)
                continue
            for j, expected in zip((0, -1), ref32):
                actual = mod._q4_gemv8(*args[j], torch.empty_like(expected), configs[name])
                delta = differences(torch, expected, actual)
                if delta:
                    failures[name] = dict(scale=scale, fp32=delta, site=j)
                    break
    table = timings(torch, graphs, repeats, sites)
    best = choose(table, failures)
    print(shape, "sites", sites, "stock", round(table["stock"]["median_us"], 3),
          "winner", best, round(table[best]["median_us"], 3), "excluded", list(failures), flush=True)
    return dict(sites=sites, rotating_weight_bytes=w.numel()*w.element_size(),
                timing=table, failures=failures, selected=best)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--shapes", nargs="+", choices=SHAPES, default=SHAPES)
    p.add_argument("--repeats", type=int, default=12)
    p.add_argument("--mib", type=int, default=192, help="minimum weight rotation per shape")
    a = p.parse_args()
    if not 128 <= a.mib <= 512 or a.repeats < 1 or len(set(a.shapes)) != len(a.shapes):
        p.error("invalid bank size, repeats, or duplicate shapes")
    os.environ["SGLANG_Q4_HOTPATH_GEMV8"] = "0"
    import torch
    import triton
    if not torch.cuda.is_available() or torch.version.hip or torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("NVIDIA SM120 required")
    torch.manual_seed(SEED)
    module = importlib.import_module("sglang.kernels.ops.gemm.sm12x_bf16_gemv")
    original = Path(module.__file__).resolve()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with patched_source("gemv8", original) as (path, manifest):
        if path == original:
            raise RuntimeError("run the probe against the unmodified eval engine")
        tuned = module_from(path, "gemv8")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        result = dict(manifest=manifest, seed=SEED, script_sha256=sha(Path(__file__)),
                      gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                      torch=str(torch.__version__), triton=triton.__version__,
                      repeats=a.repeats, min_mib=a.mib, planned=list(a.shapes),
                      scope="Synthetic BF16 eight-row projections and signed FP32 bit checks. "
                            "Timing is per projection, with weights rotated across sites.", shapes={})
        with torch.cuda.stream(stream), torch.inference_mode():
            for shape in a.shapes:
                result["shapes"][shape] = run_shape(torch, module, tuned, shape, a.mib, a.repeats)
                atomic_json(a.out, result)
        stream.synchronize()
        plan = ",".join(f"{s}={row['selected']}" for s, row in result["shapes"].items()
                        if row["selected"] != "stock") or "0"
        tuned._q4_plan(plan)
        result["plan"] = plan
        atomic_json(a.out, result)
    print("SGLANG_Q4_HOTPATH_GEMV8=" + plan)


if __name__ == "__main__":
    main()
