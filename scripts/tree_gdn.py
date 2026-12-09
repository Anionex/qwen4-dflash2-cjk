"""Measure and optionally run narrow V tiles for Qwen4's dense FP32 tree recurrence."""
import argparse
from contextlib import contextmanager
from functools import partial
import hashlib
import importlib
import json
from pathlib import Path
import statistics
import tempfile
from unittest.mock import patch

import torch

import bench
import branch_pages as pages
import branch_engine as engine
from branch_runtime import require
from hotpath_probe import capture, module_from, timings


PACKAGE = "sglang.kernels.ops.attention.linear.fused_sigmoid_gating_recurrent"
SOURCE = "0acda921a80b509b9f1cb03b74567ac28405b052a4e2aca6afddb7a52a76961e"
FORMAT = "qwen4-tree-gdn/v1"
NAMES = ("2", "4", "8", "32keep", "2keep", "4keep", "8keep")
TREES = {
    "chain": [0, 0, 1, 2, 3, 4, 5, 6],
    "fork": [0, 0, 0, 1, 2, 3, 3, 4],
    "twins": [0, 0, 1, 2, 0, 4, 5, 6],
}


def variant(source, name):
    require(name in NAMES and hashlib.sha256(source).hexdigest() == SOURCE, "wrong kernel or GDN tile")
    text = source.decode()
    anchor = "    BK = triton.next_power_of_2(K)\n    NK, NV = triton.cdiv(K, BK), triton.cdiv(V, BV)"
    require(text.count(anchor) == 1, "unexpected launch selector")
    # This isolated module is invoked only with the checked dense tree geometry.
    text = text.replace(anchor, f"    BV, num_warps = {int(name.removesuffix('keep'))}, 1\n"+anchor)
    if name.endswith("keep"):
        old = "                b_h = tl.load(cache_ptr, mask=mask_h, other=0).to(tl.float32)"
        require(text.count(old) == 1, "unexpected parent snapshot load")
        text = text.replace(old, "                if parent_step_idx != step_idx - 1:\n    "+old)
    return text


@contextmanager
def implementations(names):
    source = importlib.import_module(PACKAGE)
    path = Path(source.__file__).resolve()
    require(bench.sha(path) == SOURCE and torch.cuda.get_device_capability() == (12, 0)
            and torch.version.hip is None and source.is_arch_support_pdl(), "expected pinned SM120 CUDA source")
    spec = bench.load(bench.ROOT/"patches/sglang-hotpath-gdn8.json")
    rel, = spec["files"]
    root = path.parents[len(Path(rel).parts)-1]
    require((root/rel).resolve() == path and all(bench.sha(root/p) == sha for p, sha in spec["dependencies"].items()),
            "changed GDN runtime dependency")
    with tempfile.TemporaryDirectory(prefix="q4-tree-gdn-") as td:
        funcs = {"stock": source.fused_sigmoid_gating_delta_rule_update}
        for name in names:
            out = Path(td)/f"tree_gdn_{name}.py"
            out.write_text(variant(path.read_bytes(), name))
            funcs[name] = module_from(out, f"tree_gdn_{name}").fused_sigmoid_gating_delta_rule_update
        yield funcs


def geometry(kw):
    q, k, v = (kw[key] for key in ("q", "k", "v"))
    h, snapshots, parents = (kw.get(key) for key in
                             ("initial_state_source", "intermediate_states_buffer", "retrieve_parent_token"))
    require(q.shape == k.shape == (1, 8, 16, 128) and v.shape == (1, 8, 32, 128)
            and q.dtype == k.dtype == v.dtype == torch.bfloat16
            and parents is not None and parents.shape == (1, 8)
            and h is not None and h.dtype == torch.float32 and h.shape[1:] == (32, 128, 128)
            and snapshots is not None and snapshots.dtype == torch.float32
            and snapshots.shape[1:] == (8, 32, 128, 128)
            and kw["cu_seqlens"].shape == (2,) and kw["intermediate_state_indices"].shape == (1,)
            and kw["cache_steps"] == 8 and kw["disable_state_update"] and kw["use_qk_l2norm_in_kernel"]
            and not any(kw.get(key) for key in ("is_kda", "cache_ring", "match_cutedsl_decode"))
            and all(kw.get(key) is None for key in ("u_states_buffer", "k_states_buffer", "g_states_buffer")),
            "expected an eight-row BF16 tree with dense FP32 parent states")


def identical(a, b):
    require(a.shape == b.shape and a.dtype == b.dtype and a.element_size() in (2, 4), "changed tensor layout")
    dtype = torch.int16 if a.element_size() == 2 else torch.int32
    return torch.equal(a.contiguous().view(dtype), b.contiguous().view(dtype))


def select(checks, timing):
    require(checks and set(timing) == set(TREES), "missing tree timing or checks")
    names = set(timing["chain"])-{"stock"}
    exact = [name for name in sorted(names) if all(c["exact"].get(name) is True for c in checks)]
    def score(name):
        return statistics.mean(t[name]["median_us"] for t in timing.values())
    best = min(["stock", *exact], key=score)
    gains = {key: t["stock"]["median_us"]-t[best]["median_us"] for key, t in timing.items()}
    return dict(best=best, exact=exact, savings_us=gains, mean_saving_us=statistics.mean(gains.values()),
                target_us_per_layer=62.4)


def probe(names, sites, repeats):
    # Rotate several layers' inputs and snapshots to exceed a single layer's L2 footprint.
    torch.manual_seed(20261209)
    with implementations(names) as funcs, torch.inference_mode():
        device = torch.device("cuda", torch.cuda.current_device())
        bf = dict(device=device, dtype=torch.bfloat16)
        fp = dict(device=device, dtype=torch.float32)
        ix = dict(device=device, dtype=torch.int32)
        qkv = torch.empty(sites, 8, 8192, **bf)
        q, k, v = [x.view(sites, 1, 8, -1, 128) for x in qkv.split((2048, 2048, 4096), dim=-1)]
        a, b = torch.empty(2, sites, 8, 32, **bf).unbind()
        initial = torch.empty(sites, 2, 32, 128, 128, **fp).normal_(std=.2)
        snapshots = torch.empty(sites, 2, 8, 32, 128, 128, **fp)
        log = torch.empty(sites, 32, **fp).uniform_(-3., 1.)
        dt = torch.empty(sites, 32, **bf).normal_()
        idx = torch.ones(1, **ix)
        cu = torch.tensor([0, 8], **ix)
        parent = torch.tensor([TREES["chain"]], **ix)
        calls = [dict(A_log=log[i], a=a[i], dt_bias=dt[i], softplus_beta=1., softplus_threshold=20.,
                      q=q[i], k=k[i], v=v[i], b=b[i], initial_state_source=initial[i],
                      initial_state_indices=idx, use_qk_l2norm_in_kernel=True, cu_seqlens=cu,
                      disable_state_update=True, intermediate_states_buffer=snapshots[i],
                      intermediate_state_indices=idx, cache_steps=8, retrieve_parent_token=parent)
                 for i in range(sites)]
        geometry(calls[0])
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            qkv.normal_()
            a.normal_()
            b.normal_()
            graphs = {name: capture(torch, lambda fn=fn: [fn(**c) for c in calls]) for name, fn in funcs.items()}
            checks, timing = [], {}
            for tree, valid, scale, endpoint in (("chain", 8, 1., 2), ("fork", 8, .25, 7),
                                                ("twins", 8, 2., 6), ("fork", 5, 1., 4),
                                                ("chain", 1, 8., 0), ("fork", 0, 1., None),
                                                ("twins", 8, 0., 5)):
                cu[1] = valid
                parent.copy_(parent.new_tensor([TREES[tree]]))
                qkv.normal_().mul_(scale)
                a.normal_(std=2.)
                b.normal_(std=2.)
                if tree == "twins":
                    for tensor in (qkv, a, b):
                        tensor[:, 4:7].copy_(tensor[:, 1:4])
                source_state = initial.clone()
                exact = {}
                for name, (graph, captured) in graphs.items():
                    snapshots.fill_(-123.5)
                    graph.replay()
                    out = torch.stack(captured)
                    ok = bool(torch.isfinite(out).all() and torch.isfinite(snapshots).all())
                    ok &= identical(source_state, initial) and bool((snapshots[:, 0] == -123.5).all())
                    ok &= bool((snapshots[:, 1, valid:] == -123.5).all()) and not bool(out[:, :, valid:].count_nonzero())
                    if tree == "twins":
                        ok &= identical(out[:, :, 1:4], out[:, :, 4:7])
                        ok &= identical(snapshots[:, 1, 1:4], snapshots[:, 1, 4:7])
                    if name == "stock":
                        require(ok, "stock tree failed padding, duplicate-history or initial-state check")
                        ref_out, ref_state = out, snapshots.clone()
                    else:
                        exact[name] = ok and identical(ref_out, out) and identical(ref_state, snapshots)
                checks.append(dict(tree=tree, valid=valid, scale=scale, endpoint=endpoint, exact=exact))
                if valid == 8 and tree not in timing:
                    timing[tree] = timings(torch, graphs, repeats, sites)
                if endpoint is not None:
                    # The stock endpoint, including a noncontiguous fork, is the next round's initial state.
                    initial[:, 1].copy_(ref_state[:, 1, endpoint])
        stream.synchronize()
        return dict(schema=FORMAT, checks=checks, timing=timing, selection=select(checks, timing),
                    sites=sites, repeats=repeats, seed=20261209, gpu=torch.cuda.get_device_name(),
                    torch=str(torch.__version__), cuda=torch.version.cuda, source_sha256=SOURCE,
                    script_sha256=bench.sha(__file__),
                    scope="Dense FP32 tree GDN recurrence only. All three parent layouts weighted equally.")


def scheduler(tile, policy, *args, **kwargs):
    from sglang.srt.layers.attention.linear.kernels import gdn_triton
    original, count = gdn_triton.fused_sigmoid_gating_delta_rule_update, set()
    capture_linear = pages.dual.capture_linear
    with implementations([tile]) as funcs:
        def run(*a, **kw):
            if kw.get("retrieve_parent_token") is None:
                return original(*a, **kw)
            require(not a, "unexpected positional tree GDN arguments")
            geometry(kw)
            if torch.cuda.is_current_stream_capturing():
                count.add(kw["A_log"].data_ptr())
            return funcs[tile](**kw)

        def check(worker, ctx, graph_type):
            require(len(count) == 30, "missing short-tree GDN graph layers")
            return capture_linear(worker, ctx, graph_type)

        with (patch.object(gdn_triton, "fused_sigmoid_gating_delta_rule_update", run),
              patch.object(pages.dual, "capture_linear", check)):
            return pages.scheduler(policy, *args, **kwargs)


def engine_class(base, policy, *, tile):
    require(tile in NAMES, "unsupported GDN tile")
    class TreeGDNEngine(base):
        run_scheduler_process_func = staticmethod(partial(scheduler, tile, policy))
    return TreeGDNEngine


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, add_help=False, allow_abbrev=False)
    p.add_argument("--probe-gdn", type=Path)
    p.add_argument("--plan", type=Path)
    p.add_argument("--tiles", nargs="+", choices=NAMES, default=list(NAMES))
    p.add_argument("--sites", type=int, default=4)
    p.add_argument("--trials", type=int, default=30)
    a, rest = p.parse_known_args(argv)
    if a.probe_gdn:
        require(not rest and not a.plan and not a.probe_gdn.exists() and 1 <= a.sites <= 8
                and a.trials > 0 and len(set(a.tiles)) == len(a.tiles), "invalid probe settings")
        result = probe(a.tiles, a.sites, a.trials)
        a.probe_gdn.parent.mkdir(parents=True, exist_ok=True)
        bench.atomic_json(a.probe_gdn, result)
        print(json.dumps(result["selection"]), flush=True)
        return
    require(a.plan is not None, "use --probe-gdn FILE first, then --plan FILE")
    plan = bench.load(a.plan)
    sel = select(plan["checks"], plan["timing"])
    require(plan["schema"] == FORMAT and plan["source_sha256"] == SOURCE
            and plan["script_sha256"] == bench.sha(__file__) and sel == plan["selection"]
            and plan["torch"] == str(torch.__version__) and plan["cuda"] == torch.version.cuda
            and plan["gpu"] == torch.cuda.get_device_name(), "different probe or GPU runtime")
    tile = sel["best"]
    if tile == "stock":
        print("Stock dense recurrence selected. Running the pages baseline.", flush=True)
        return pages.main(rest)
    sources = bench.engine_sources
    def ledger(*args, **kw):
        return {**sources(*args, **kw), "tree/tree_gdn.py": bench.sha(__file__),
                "tree/gdn-plan": bench.sha(a.plan), "tree/gdn-base": SOURCE}
    with (patch.object(pages, "engine_class", partial(engine_class, tile=tile)),
          patch.object(bench, "engine_sources", ledger)):
        return pages.main(rest)


if __name__ == "__main__":
    main()
