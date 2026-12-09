"""SM120 graph probe for Qwen4 GDN tuple verification followed by the real gated norm."""
import argparse
import importlib
import os
from pathlib import Path
from unittest.mock import patch

from common import atomic_json
from hotpath_probe import capture, module_from, patched_source, sha, timings


TILES = ("2", "4", "8", "16", "2f", "4f", "8f", "16f")
SEED = 20261209
FIELDS = ("out", "norm", "rstd", "u", "k", "g")


def differences(torch, expected, actual):
    """Include signed zeros. Reject non-finite outputs and dtype or shape mismatches."""
    if expected.shape != actual.shape or expected.dtype != actual.dtype:
        raise ValueError("shape or dtype changed")
    if not torch.isfinite(expected).all().item() or not torch.isfinite(actual).all().item():
        raise ValueError("unexpected nonfinite value")
    dtype = {2: torch.int16, 4: torch.int32}[expected.element_size()]
    different = expected.contiguous().view(dtype) != actual.contiguous().view(dtype)
    count = different.sum().item()
    if not count:
        return 0
    return dict(words=count, max_abs=(actual.float() - expected.float()).abs().max().item(),
                first=different.nonzero()[0].tolist())


def fastest(checks, timing, names=TILES):
    eligible = [k for k in names if k in timing and checks and
                all(k in c["diff"] and not c["diff"][k] for c in checks)]
    return min(["stock", *eligible], key=lambda key: timing[key]["median_us"])


def probe(torch, source, tuned, norm, sites, repeats, tiles):
    if not source.is_arch_support_pdl() or not tuned._Q4_SM120:
        raise RuntimeError("this probe requires SM120 and PDL")
    bf, fp = torch.bfloat16, torch.float32

    def buf(*shape, dt=bf):
        return torch.empty(shape, device="cuda", dtype=dt)

    qkv = buf(sites, 8, 8192).normal_()
    q, k, v = [p.view(sites, 1, 8, -1, 128) for p in qkv.split((2048, 2048, 4096), dim=-1)]
    a, b = buf(2, sites, 8, 32).normal_().unbind()
    log = buf(sites, 32, dt=fp).uniform_(-3., 1.)
    dt = buf(sites, 32).normal_()
    state = buf(sites, 2, 32, 128, 128, dt=fp).normal_(std=.1)
    z, w = buf(sites, 256, 128).normal_(), buf(sites, 128).normal_(mean=1., std=.1)
    idx = torch.tensor([1], device="cuda", dtype=torch.int32)
    cu = torch.tensor([0, 8], device="cuda", dtype=torch.int32)
    args = [dict(A_log=log[i], a=a[i], dt_bias=dt[i], softplus_beta=1., softplus_threshold=20.,
                 q=q[i], k=k[i], v=v[i], b=b[i], initial_state_source=state[i],
                 initial_state_indices=idx, use_qk_l2norm_in_kernel=True, cu_seqlens=cu,
                 disable_state_update=True, intermediate_state_indices=idx, cache_steps=8)
            for i in range(sites)]
    # Separate output storage per graph. Slot 0 and padded tuple rows must survive unchanged.
    graphs, banks = {}, {}
    for name in ("stock", "serial_norm", *tiles):
        mod = source if name in ("stock", "serial_norm") else tuned
        before = tuned._Q4_HITS
        tuned._Q4_TILE = tuned._q4_tile(name if mod is tuned else "0")
        u, key, gate = banks[name] = tuple(buf(sites, 2, 8, 32, *tail, dt=fp).zero_()
                                          for tail in ((128,), (128,), ()))

        def run():
            out = []
            for i, call in enumerate(args):
                core = mod.fused_sigmoid_gating_delta_rule_update(
                    **call, u_states_buffer=u[i], k_states_buffer=key[i], g_states_buffer=gate[i])
                y, _, rstd = norm._layer_norm_fwd(core.reshape(256, 128), w[i], None, 1e-6, z=z[i],
                                                  is_rms_norm=True, activation="sigmoid")
                out.append((core, y, rstd))
            return out

        # Reproduce the observed 256x1-warp grid without initializing a scheduler.
        # The serial control disables PDL only on the norm in this probe process.
        with patch.object(norm, "calc_rows_per_block", return_value=1), \
             patch.object(norm, "is_arch_support_pdl", return_value=name != "serial_norm"):
            graphs[name] = capture(torch, run)
        if mod is tuned and tuned._Q4_HITS == before:
            raise RuntimeError(f"unexpected GDN fallback for {name}")

    checks = []
    for valid, scale in ((8, 1.), (5, .25), (1, 8.), (0, 1.), (8, 0.), (8, 2.)):
        cu[1:].fill_(valid)
        qkv.normal_().mul_(scale)
        a.normal_(std=3.)
        b.normal_(std=3.)
        state.normal_(std=.2)
        inputs = state.clone()
        diff = {}
        for name, (graph, outs) in graphs.items():
            for tensor in banks[name]:
                tensor.fill_(-123.5)
            graph.replay()
            values = [torch.stack(parts) for parts in zip(*outs)] + list(banks[name])
            for tensor in banks[name]:
                if (tensor[:, 0] != -123.5).any().item() or (tensor[:, 1, valid:] != -123.5).any().item():
                    raise ValueError(f"{name} overwrote noncommitted tuple storage")
            if valid < 8 and values[0][:, :, valid:].count_nonzero().item():
                raise ValueError(f"{name} failed to zero verification padding")
            if not torch.equal(inputs, state):
                raise ValueError(f"{name} changed the input recurrent state")
            if name == "stock":
                reference = values
                continue
            discrepancies = {f: differences(torch, base, candidate)
                             for f, base, candidate in zip(FIELDS, reference, values)}
            diff[name] = {key: value for key, value in discrepancies.items() if value}
        if diff["serial_norm"]:
            raise RuntimeError("disabling norm PDL changed stock output")
        checks.append(dict(valid=valid, scale=scale, diff=diff))
    timing = timings(torch, graphs, repeats, sites)
    return dict(checks=checks, timing=timing, fastest_exact=fastest(checks, timing, tiles),
                scope="Synthetic BF16 strided QKV + FP32 tuple GDN + BF16 sigmoid RMSNorm, "
                      "per layer. Excludes convolution, projection and post-accept replay.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sites", type=int, default=8)
    p.add_argument("--repeats", type=int, default=40)
    p.add_argument("--tiles", nargs="+", choices=TILES, default=TILES)
    a = p.parse_args()
    if not 1 <= a.sites <= 30 or a.repeats < 1 or len(set(a.tiles)) != len(a.tiles):
        p.error("invalid sites, repeats or duplicate tiles")
    os.environ["SGLANG_Q4_HOTPATH_GDN8"] = "0"
    import torch
    import triton
    if not torch.cuda.is_available() or torch.version.hip or torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("NVIDIA SM120 required")
    torch.manual_seed(SEED)
    stock = importlib.import_module("sglang.kernels.ops.attention.linear.fused_sigmoid_gating_recurrent")
    norm = importlib.import_module("sglang.kernels.ops.attention.fla.layernorm_gated")
    original = Path(stock.__file__).resolve()
    with patched_source("gdn8", original) as (path, manifest):
        if path == original:
            raise RuntimeError("run the probe against the unmodified eval engine")
        tuned = module_from(path, "gdn8")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.inference_mode():
            result = probe(torch, stock, tuned, norm, a.sites, a.repeats, a.tiles)
        stream.synchronize()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    result.update(manifest=manifest, script_sha256=sha(Path(__file__)), seed=SEED, sites=a.sites,
                  repeats=a.repeats, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  cuda=torch.version.cuda, triton=triton.__version__)
    atomic_json(a.out, result)
    print({k: round(v["median_us"], 3) for k, v in result["timing"].items()})
    print("bitwise failures", {k: sum(bool(c["diff"][k]) for c in result["checks"]) for k in a.tiles})
    print("fastest exact", result["fastest_exact"])


if __name__ == "__main__":
    main()
