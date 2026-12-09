"""Check four-row GDN verification including alternating 8/4 graphs on the same tuple pools."""
import argparse
from contextlib import contextmanager
import importlib
import json
import os
from pathlib import Path
from unittest.mock import patch

from common import atomic_json
from hotpath_gdn import FIELDS, SEED, TILES, differences, fastest
from hotpath_probe import PATCHES, capture, module_from, patched_source, sha, timings


@contextmanager
def staged(original):
    """Apply GDN8 then GDN4 to scratch files, checking both locks and preserving the eval tree."""
    with patched_source("gdn8", original) as (eight, lock8):
        if eight == original:
            raise ValueError("the probe requires the unchanged eval engine")
        [rel] = lock8["files"]
        depth = len(Path(rel).parts) - 1
        src, tmp = original.parents[depth], eight.parents[depth]
        manifest = json.loads((PATCHES / "sglang-hotpath-gdn4.json").read_bytes())
        for dep in manifest["dependencies"]:
            if not dep.startswith("python/sglang/") or ".." in Path(dep).parts or dep == rel:
                raise ValueError("unexpected GDN4 dependency")
            (tmp / dep).parent.mkdir(parents=True, exist_ok=True)
            (tmp / dep).write_bytes((src / dep).read_bytes())
        with patched_source("gdn4", eight) as (four, lock4):
            yield four, {"gdn8": lock8, "gdn4": lock4}


def sequence(pitch):
    short = [(4, 4, 1.), (4, 3, .25), (4, 1, 8.), (4, 0, 1.), (4, 4, 0.), (4, 4, 2.)]
    if pitch == 4:
        return short
    if pitch != 8:
        raise ValueError("expected a four- or eight-row ring")
    return [(8, 8, .5), short[0], (8, 8, 1.), short[1], short[2],
            (8, 5, 1.), short[3], short[4], (8, 8, 2.), short[5]]


def probe(torch, stock, mod, norm, args, steps, pitch):
    if not stock.is_arch_support_pdl() or not mod._Q4_SM120:
        raise RuntimeError("this probe requires SM120 and PDL")
    sites = args.sites

    def buf(*shape, dt=torch.bfloat16):
        return torch.empty((sites, *shape), device="cuda", dtype=dt)

    qkv = buf(8, 8192).normal_()
    q, k, v = [p.view(sites, 1, 8, -1, 128) for p in qkv.split((2048, 2048, 4096), dim=-1)]
    a, b = buf(8, 32).normal_(), buf(8, 32).normal_()
    log = buf(32, dt=torch.float32).uniform_(-3., 1.)
    dt, w = buf(32).normal_(), buf(128).normal_(mean=1., std=.1)
    z, state = buf(256, 128).normal_(), buf(2, 32, 128, 128, dt=torch.float32).normal_(std=.1)
    idx = torch.tensor([1], device="cuda", dtype=torch.int32)
    slot = torch.tensor([2], device="cuda", dtype=torch.int32)
    cu = torch.tensor([0, 4], device="cuda", dtype=torch.int32)
    banks, graphs = {}, {width: {} for width in sorted({4, pitch})}
    for name in ("stock", *args.tiles):
        impl = stock if name == "stock" else mod
        mod._Q4_TILE4 = mod._q4_tile("0" if impl is stock else name)
        mod._Q4_TILE = mod._q4_tile(args.long_tile)
        mod._Q4_HITS4.clear()
        mod._Q4_HITS = 0
        u, key, gate = banks[name] = tuple(buf(3, pitch, 32, *tail, dt=torch.float32).zero_()
                                          for tail in ((128,), (128,), ()))
        for width in graphs:
            cu[1:].fill_(width)

            def run():
                outs = []
                for i in range(sites):
                    core = impl.fused_sigmoid_gating_delta_rule_update(
                        A_log=log[i], a=a[i, :width], b=b[i, :width], dt_bias=dt[i],
                        softplus_beta=1., softplus_threshold=20., q=q[i, :, :width],
                        k=k[i, :, :width], v=v[i, :, :width], initial_state_source=state[i],
                        initial_state_indices=idx, use_qk_l2norm_in_kernel=True, cu_seqlens=cu,
                        disable_state_update=True, intermediate_state_indices=slot,
                        cache_steps=steps if width == 4 else 8,
                        u_states_buffer=u[i], k_states_buffer=key[i], g_states_buffer=gate[i])
                    y, _, rstd = norm._layer_norm_fwd(
                        core.reshape(32*width, 128), w[i], None, 1e-6, z=z[i, :32*width],
                        is_rms_norm=True, activation="sigmoid")
                    outs.append((core, y, rstd))
                return outs

            with patch.object(norm, "calc_rows_per_block", return_value=1):
                graphs[width][name] = capture(torch, run)
        if impl is mod and (mod._Q4_HITS4 != {(steps, pitch)} or (pitch == 8 and not mod._Q4_HITS)):
            raise RuntimeError(f"unexpected fallback in {name} steps={steps} pitch={pitch}")
        for tensor in banks[name]:
            tensor.fill_(-123.5)

    checks = []
    for width, valid, scale in sequence(pitch):
        cu[1:].fill_(valid)
        qkv.normal_().mul_(scale)
        a.normal_(std=3.)
        b.normal_(std=3.)
        state.normal_(std=.2)
        inputs = state.clone()
        diff = {}
        for name, (graph, outs) in graphs[width].items():
            old = [t.clone() for t in banks[name]]
            graph.replay()
            values = [torch.stack(parts) for parts in zip(*outs)] + list(banks[name])
            for before, after in zip(old, banks[name]):
                if (not torch.equal(before[:, :2], after[:, :2]) or
                        not torch.equal(before[:, 2, valid:], after[:, 2, valid:])):
                    raise ValueError(f"{name} overwrote a different slot or a stale tail")
            if valid < width and values[0][:, :, valid:].count_nonzero().item():
                raise ValueError(f"{name} failed to zero the padded output")
            if not torch.equal(state, inputs):
                raise ValueError(f"{name} mutated the initial state")
            if name == "stock":
                ref = values
                continue
            errors = {f: differences(torch, base, test) for f, base, test in zip(FIELDS, ref, values)}
            diff[name] = {key: val for key, val in errors.items() if val}
        checks.append(dict(width=width, valid=valid, scale=scale, diff=diff))
    # The final sequence element leaves cu_seqlens at [0,4].
    table = timings(torch, graphs[4], args.repeats, sites)
    print(f"cache_steps={steps} pitch={pitch}", {k: round(v["median_us"], 3) for k, v in table.items()},
          "mismatches", {k: sum(bool(c["diff"][k]) for c in checks) for k in args.tiles}, flush=True)
    return dict(cache_steps=steps, pitch=pitch, checks=checks, timing=table)


def winner(layouts, tiles):
    if [(row["cache_steps"], row["pitch"]) for row in layouts] != [(4, 8), (4, 4), (8, 8)]:
        raise ValueError("expected all three tuple layouts")
    return fastest([check for row in layouts for check in row["checks"]], layouts[0]["timing"], tiles)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sites", type=int, default=4)
    p.add_argument("--repeats", type=int, default=40)
    p.add_argument("--tiles", nargs="+", choices=TILES, default=TILES)
    p.add_argument("--long-tile", choices=TILES, default="2f")
    args = p.parse_args()
    if not 1 <= args.sites <= 30 or args.repeats <= 0 or len(set(args.tiles)) != len(args.tiles):
        p.error("invalid sites, repeats or duplicate tiles")
    os.environ["SGLANG_Q4_HOTPATH_GDN8"] = os.environ["SGLANG_Q4_HOTPATH_GDN4"] = "0"
    import torch
    import triton
    if not torch.cuda.is_available() or torch.version.hip or torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("NVIDIA SM120 required")
    torch.manual_seed(SEED)
    stock = importlib.import_module("sglang.kernels.ops.attention.linear.fused_sigmoid_gating_recurrent")
    norm = importlib.import_module("sglang.kernels.ops.attention.fla.layernorm_gated")
    with staged(Path(stock.__file__).resolve()) as (path, locks):
        mod = module_from(path, "gdn4")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.inference_mode():
            layouts = [probe(torch, stock, mod, norm, args, steps, pitch)
                       for steps, pitch in ((4, 8), (4, 4), (8, 8))]
        stream.synchronize()
    best = winner(layouts, args.tiles)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.out, dict(manifests=locks, layouts=layouts, seed=SEED, sites=args.sites,
                              repeats=args.repeats, long_tile=args.long_tile, fastest_exact=best,
                              script_sha256=sha(Path(__file__)), gpu=torch.cuda.get_device_name(),
                              torch=str(torch.__version__), cuda=torch.version.cuda, triton=triton.__version__,
                              scope="GDN + sigmoid norm only. Select by four-row latency with pitch eight "
                                    "among tiles exactly matching all layouts. No post-accept reconstruction."))
    print("fastest exact", best)


if __name__ == "__main__":
    main()
