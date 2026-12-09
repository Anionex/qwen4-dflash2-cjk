"""Optional first-divergence checks on selected Qwen4 layers during tree_control.py."""
import argparse
from functools import partial
from unittest.mock import patch

import torch

import tree_control as control
from branch_runtime import WIDTH, require


SCHEDULER, METRICS = control.scheduler, control.metrics
STAGES = ("entry", "ple", "attention_input", "gdn_output", "qsa_output")


def compare(reference, current):
    """One host read per comparison. Retain only per-stage counts and absolute maxima."""
    require(set(reference) == set(current) and reference, "different layer inventories")
    keys = sorted(current, key=lambda k: (k[0], STAGES.index(k[1])))
    values = []
    for key in keys:
        a, b = reference[key], current[key]
        require(a.shape == b.shape, "different activation shapes")
        delta = (a.float()-b.float()).abs()
        values.append(torch.stack([(delta != 0).sum().float(), delta.max()]))
    rows = torch.stack(values).tolist()
    result = [dict(layer=key[0], stage=key[1], different=int(n), elements=current[key].numel(), max_abs=value)
              for key, (n, value) in zip(keys, rows, strict=True)]
    require(all(x["max_abs"] >= 0 and x["max_abs"] < float("inf") for x in result),
            "nonfinite layer activation")
    return dict(first=next((x for x in result if x["different"]), None), stages=result)


class Trace:
    def __init__(self, layers, rounds):
        self.layers, self.rounds = layers, rounds
        self.buffers, self.ref, self.captured = {}, {}, {False: set(), True: set()}

    def save(self, active, layer, stage, tensor):
        if layer not in self.layers:
            return
        # Certain stage inputs are carried as deferred objects. Leave them
        # untouched. Attention input and backend output are always tensors.
        if not torch.is_tensor(tensor):
            require(stage == "entry", "non-tensor layer output")
            return
        require(tensor.ndim >= 2 and (tensor.shape[0] == WIDTH or tensor.shape[:2] == (1, WIDTH)),
                "unexpected verification activation geometry")
        values = tensor.reshape(WIDTH, -1)
        key = (int(layer), stage)
        if key not in self.buffers:
            self.buffers[key] = torch.empty_like(values)
        require(self.buffers[key].shape == values.shape and self.buffers[key].dtype == values.dtype,
                "different native and tree activation shapes")
        self.buffers[key].copy_(values)
        self.captured[active].add(key)

    def attach(self, ctx, q, gdn, qsa):
        prep = q.Qwen4ExpLayerExtensionMixin._prepare_attn_stage
        ple = q.Qwen4ExpPLELayer.forward
        gd, qs = gdn.forward_extend, qsa.forward_extend

        def entry(layer, hidden_states, forward_batch, *args, **kwargs):
            live = forward_batch.forward_mode.is_target_verify()
            if live:
                self.save(ctx.active, layer.layer_id, "entry", hidden_states)
            out = prep(layer, hidden_states, forward_batch, *args, **kwargs)
            if live:
                self.save(ctx.active, layer.layer_id, "attention_input", out)
            return out

        def embed(layer, hidden_states, forward_batch, *args, **kwargs):
            out = ple(layer, hidden_states, forward_batch, *args, **kwargs)
            if forward_batch.forward_mode.is_target_verify():
                self.save(ctx.active, layer.layer_id, "ple", out)
            return out

        def linear(backend, layer, forward_batch, *args, **kwargs):
            out = gd(backend, layer, forward_batch, *args, **kwargs)
            if forward_batch.forward_mode.is_target_verify():
                self.save(ctx.active, layer.layer_id, "gdn_output", out)
            return out

        def sparse(backend, q, k, v, layer, forward_batch, *args, **kwargs):
            out = qs(backend, q, k, v, layer, forward_batch, *args, **kwargs)
            if forward_batch.forward_mode.is_target_verify():
                self.save(ctx.active, layer.layer_id, "qsa_output", out)
            return out

        q.Qwen4ExpLayerExtensionMixin._prepare_attn_stage = entry
        q.Qwen4ExpPLELayer.forward = embed
        gdn.forward_extend, qsa.forward_extend = linear, sparse

    def check(self, case, cursor, plan):
        if cursor >= self.rounds:
            return None
        require(self.captured[True] == self.captured[False]
                and all((i, "attention_input") in self.buffers and
                        (i, "qsa_output" if i%4 == 3 else "gdn_output") in self.buffers
                        for i in self.layers), "requested layers were not captured in both graphs")
        if case == "native" and not cursor:
            self.ref.clear()
        current = {k: x[plan.path] for k, x in self.buffers.items()}
        reference = {"native": None, "repeat": "native", "chain": "native",
                     "clone": "chain", "move": "clone"}[case]
        report = dict(round=cursor, positions=len(plan.path), reference=reference)
        if reference is not None:
            report["selected"] = compare(self.ref[reference, cursor], current)
        if plan.pairs:
            left, right = map(list, zip(*plan.pairs))
            report["twins"] = compare({k: x[left] for k, x in self.buffers.items()},
                                      {k: x[right] for k, x in self.buffers.items()})
        if case in ("native", "chain", "clone"):
            self.ref[case, cursor] = current  # Advanced indexing above creates independent storage.
        return report


def scheduler(layers, rounds, jobs, *args, **kwargs):
    trace = Trace(layers, rounds)
    original = control.engine.install_attention

    def attention(ctx, q, conv, gdn, qsa):
        original(ctx, q, conv, gdn, qsa)
        trace.attach(ctx, q, gdn, qsa)

    class Observed(control.Control):
        def install(self, worker, ctx, module):
            super().install(worker, ctx, module)
            accept, dump = worker._accept_block, worker.dump_info_records
            self.layer_reports = []

            def record(**kw):
                if self.cursor < len(self.steps):
                    if self.cursor == 0:
                        self.layer_reports = []
                    item = trace.check(self.case, self.cursor, self.plan)
                    if item:
                        self.layer_reports.append(item)
                return accept(**kw)

            def info():
                value = dump()
                value["control"]["layers"] = self.layer_reports if self.cursor else []
                return value

            worker._accept_block, worker.dump_info_records = record, info

    with patch.object(control.engine, "install_attention", attention), patch.object(control, "Control", Observed):
        return SCHEDULER(jobs, *args, **kwargs)


def metrics(row, cases):
    result = METRICS(row, cases)
    result["layer_rounds"] = {k: v["layers"] for k, v in cases.items()}
    result["layer_script_sha256"] = control.bench.sha(__file__)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, add_help=False, allow_abbrev=False)
    p.add_argument("--layers", default="0,1,2,3,4,7,11,19,27,35,39")
    p.add_argument("--first-rounds", type=int, default=2)
    a, rest = p.parse_known_args(argv)
    layers = tuple(map(int, a.layers.split(",")))
    require(layers and len(set(layers)) == len(layers) and 0 <= min(layers) <= max(layers) < 40
            and 1 <= a.first_rounds <= 8, "use distinct zero-based layer IDs and 1 to 8 rounds")
    with (patch.object(control, "scheduler", partial(scheduler, layers, a.first_rounds)),
          patch.object(control, "metrics", metrics)):
        return control.main(rest)


if __name__ == "__main__":
    main()
