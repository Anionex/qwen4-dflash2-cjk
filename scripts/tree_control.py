"""Untimed paired linear, diagonal-tree and duplicate-branch checks on validation data."""
import argparse
from collections import Counter
from functools import partial
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

import bench
import branch_dual as dual
import branch_engine as engine
import branch_replay as replay
from branch_runtime import WIDTH, require
from branch_tree import Choice, eligible
from continuation_audit import nonsealed


CASES = ("native", "chain", "repeat", "clone", "move")
SCHEMA = "qwen4-tree-control/v1"


def layout(case, values):
    """Order all physical rows identically in each pair. Never include the future bonus."""
    n = len(values)
    require(1 <= n <= WIDTH and case in CASES, "invalid verification window")
    main = max(3, n-1) if case in ("clone", "move") else WIDTH-1
    forks = WIDTH-1-main
    depths = list(range(main+1)) + list(range(1, forks+1))
    lanes = [0]*(main+1) + [2]*forks
    physical = [values[d] if d < n else 0 for d in depths]
    pairs = [(i, main+i) for i in range(1, min(n-1, forks)+1)]
    path = list(range(n))
    if case == "move" and 1 < n <= forks+1:
        path = [0, *(j for _, j in pairs)]
    require([physical[j] for j in path] == values, "changed forced prefix")
    return SimpleNamespace(depths=depths, lanes=lanes, tokens=physical, path=path, pairs=pairs)


def predict(target, logits, path, truth, twins):
    """Read real target predictions before replacing any continuation token."""
    if target is None:
        target = logits.argmax(-1)
    ids = target.reshape(-1).tolist()
    require(len(ids) == WIDTH, "wrong verification shape")
    matched = [ids[i] for i in path]
    gaps = [None]*len(path)
    distances = [None]*len(twins)
    if logits is not None:
        require(logits.shape == (WIDTH, 248320), "unexpected target head")
        selected = logits[path, matched].float()
        gaps = (selected-logits[path, truth].float()).tolist()
        if twins:
            left, right = zip(*twins)
            distances = (logits[list(left)].float()-logits[list(right)].float()).abs().amax(-1).tolist()
        require(all(0 <= x < math.inf for x in gaps+distances), "invalid logits")
    return list(zip(matched, gaps)), [(int(ids[i] != ids[j]), d)
                                      for (i, j), d in zip(twins, distances, strict=True)]


class Control:
    def __init__(self, jobs):
        self.jobs = iter(jobs)
        self.case = None
        self.steps = []
        self.cursor = 0
        self.scores, self.twins, self.moves = [], [], []

    def active(self, prompt, cap):
        require(eligible(prompt, cap), "non-short request in paired check")
        return self.case not in ("native", "repeat")

    def install(self, worker, ctx, module):
        """Wrap the already captured dual engine. The original recurrent/KV commits stay active."""
        forward, dump = worker.forward_batch_generation, worker.dump_info_records
        prepare = module.DFlashVerifyInput.prepare_for_verify
        accept = worker._accept_block
        tree = ctx.tree

        def dispatch(batch, *args, **kwargs):
            if batch.forward_mode.is_idle():
                return forward(batch, *args, **kwargs)
            prefill = batch.forward_mode.is_extend() or batch.is_extend_in_batch
            if prefill:
                self.case, row = next(self.jobs)
                require(self.cursor == len(self.steps) and batch.input_ids.reshape(-1).tolist() == row["input_ids"],
                        "unfinished replay or wrong prompt order")
                self.truth, self.prompt = row["output_ids"], len(row["input_ids"])
                self.steps, self.cursor = replay.schedule(row), 0
                self.scores, self.twins, self.moves = [], [], []
            result = forward(batch, *args, **kwargs)
            if prefill:
                first = int(result.next_token_ids.item())
                self.scores.append((first, None))
                if first != self.truth[0]:
                    with torch.inference_mode():
                        result.next_token_ids.fill_(self.truth[0])
                        result.next_draft_input.bonus_tokens.fill_(self.truth[0])
            return result

        def force(spec, batch, target_worker, **kw):
            if self.cursor >= len(self.steps) or batch.forward_mode.is_idle():
                return prepare(spec, batch, target_worker, **kw)
            step = self.steps[self.cursor]
            off, n = step["offset"], step["n"]
            block = spec.draft_token.reshape(-1)
            pos = self.prompt+off
            require(int(block[0].item()) == self.truth[off]
                    and spec.positions.reshape(-1).tolist() == list(range(pos, pos+WIDTH)),
                    "anchor or physical positions differ from recording")
            plan = self.plan = layout(self.case, self.truth[off:off+n])
            block.copy_(block.new_tensor(plan.tokens))
            if ctx.active:
                tree.depth.copy_(tree.depth.new_tensor(plan.depths))
                tree.lane.copy_(tree.lane.new_tensor(plan.lanes))
                tree._layout()
            fb, graph = prepare(spec, batch, target_worker, **kw)
            expected = [pos+d for d in plan.depths]
            require(graph and fb.positions.reshape(-1).tolist() == expected,
                    "target graph or logical positions changed")
            axes = getattr(fb, "mrope_positions", None)
            if axes is not None:
                require(axes.reshape(-1, WIDTH).tolist() == [expected]*3, "misaligned text mRoPE")
            return fb, graph

        def compare(**kw):
            if self.cursor >= len(self.steps):
                return accept(**kw)  # A discarded speculative launch.
            step, plan = self.steps[self.cursor], self.plan
            off, n = step["offset"], step["n"]
            require(kw["candidates"].reshape(-1).tolist() == plan.tokens
                    and kw["prefix_lens"].item() == self.prompt+off, "wrong physical block or prefix")
            truth = self.truth[off+1:off+1+n]
            scores, twins = predict(kw.get("target_predict"), kw.get("next_token_logits"),
                                    plan.path, truth, plan.pairs)
            self.scores.extend(scores)
            self.twins.extend(twins)
            self.cursor += 1
            prefix = kw["prefix_lens"]
            length = prefix.new_full((1,), n, dtype=torch.int32)
            tokens = prefix.new_tensor([truth+[0]*(WIDTH-n)], dtype=torch.long)
            bonus = tokens[:, n-1].contiguous()
            if ctx.active:
                endpoint = tree.nodes.new_tensor([plan.path[-1]])
                path = tree.paths.index_select(0, endpoint).flatten()
                require(path[:n].tolist() == plan.path, "wrong gathered tree path")
                ctx.choice = Choice(endpoint, path, length-1, tokens, bonus)
                if plan.path[-1] != n-1:
                    self.moves.append(off+n)
            return module.BlockAccept(tokens=tokens, num_correct_drafts=length-1, accept_lens=length,
                                      bonus_tokens=bonus, new_seq_lens=prefix+n, cap_trim_lens=None)

        def info():
            state = dump()
            state["control"] = dict(case=self.case, steps=self.cursor, scores=self.scores,
                                    twins=self.twins, moves=self.moves)
            return state

        worker.forward_batch_generation = dispatch
        worker.dump_info_records = info
        worker._accept_block = compare
        module.DFlashVerifyInput.prepare_for_verify = force


def scheduler(jobs, *args, **kwargs):
    original, check = dual.capture_linear, Control(jobs)

    def capture(worker, ctx, graph_type):
        original(worker, ctx, graph_type)
        from sglang.srt.speculative import dflash_worker_v2
        check.install(worker, ctx, dflash_worker_v2)

    with (patch.object(dual, "capture_linear", capture), patch.object(dual, "eligible", check.active),
          patch.object(engine, "eligible", check.active)):
        return dual.scheduler("chain7", *args, **kwargs)


def metrics(row, cases):
    """Report positions and gaps without exporting predictions or prompt token IDs."""
    steps = replay.schedule(row)
    size = len(row["output_ids"])
    anchors = {s["offset"]+1 for s in steps}
    require("native" in cases and all(len(c["scores"]) == size for c in cases.values()),
            "incomplete paired replay")
    result = dict(id=row["id"], trial=row["trial"], lang=row["lang"], positions=size,
                  verifies=len(steps), cases={}, pairs={})
    for name, case in cases.items():
        gaps = [gap for _, gap in case["scores"] if gap is not None]
        distances = [x for _, x in case["twins"] if x is not None]
        result["cases"][name] = dict(
            recorded_different=sum(x != y for (x, _), y in zip(case["scores"], row["output_ids"], strict=True)),
            max_recorded_gap=max(gaps, default=None), moves=len(case["moves"]),
            twins=len(case["twins"]), twin_argmax_different=sum(x for x, _ in case["twins"]),
            twin_logit_pairs=len(distances), twin_logits_different=sum(x > 0 for x in distances),
            max_twin_logit_delta=max(distances, default=None))
    for a, b in (("native", "chain"), ("native", "repeat"), ("chain", "clone"), ("clone", "move")):
        if a not in cases or b not in cases:
            continue
        moved = {i+1 for i in cases[b]["moves"]}
        group = Counter()
        errors = []
        for i, ((first, _), (second, _)) in enumerate(zip(cases[a]["scores"], cases[b]["scores"], strict=True)):
            part = ("prefill" if not i else "after_move" if i in moved else
                    "first_anchor" if i == 1 else "anchor" if i in anchors else "within")
            for key in (part, "all"):
                group[key] += 1
                group[key+"_different"] += int(first != second)
            if first != second:
                errors.append(i)
        result["pairs"][a+"/"+b] = dict(counts=dict(group), offsets=errors)
    return result


def totals(rows):
    pairs, cases = {}, {}
    for row in rows:
        for name, data in row["pairs"].items():
            pairs.setdefault(name, Counter()).update(data["counts"])
        for name, data in row["cases"].items():
            dst = cases.setdefault(name, {})
            for k, value in data.items():
                if value is None:
                    continue
                dst[k] = max(dst.get(k, 0), value) if k.startswith("max_") else dst.get(k, 0)+value
    return dict(requests=len(rows), positions=sum(r["positions"] for r in rows), cases=cases, pairs=pairs)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server", type=Path, required=True)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, default=3)
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--chain-only", action="store_true", help="Skip the two duplicate-branch passes.")
    a = p.parse_args(argv)
    raw, server, out = map(nonsealed, (a.raw, a.server, a.out))
    require(min(a.limit, a.timeout) > 0 and out.suffix == ".json" and not out.exists(),
            "use positive limits and a new JSON path")
    require(not any(v for k, v in os.environ.items() if k.startswith(("Q4_DYNAMIC_", "SGLANG_Q4_"))),
            "clear other engine variants")
    manifest, rows = replay.inputs(raw, a.limit)
    args = SimpleNamespace(server=server, mode=manifest["mode"], context_length=manifest["resolved"]["context_length"])
    config, kind, draft, cfg_sha = bench.configure(args, None)
    require(kind == "DFLASH" and bench.sha(server) == manifest["server_json_sha256"]
            and (draft, cfg_sha) == (manifest["draft_sha256"], manifest["draft_config_sha256"]),
            "changed server or draft")
    bench.check_target(Path(config["model_path"]), raw.parents[2])
    import sglang
    from sglang.srt.entrypoints.engine import Engine
    sources = bench.engine_sources(sglang, require_dmtp=True, require_qsa=True)
    require(sources == {k: v for k, v in manifest["hardware"]["engine_source"].items()
                        if not k.startswith("tree/")}, "different base engine")
    cases = CASES[:3] if a.chain_only else CASES
    jobs = [(case, row) for row in rows for case in cases]

    class Probe(Engine):
        run_scheduler_process_func = staticmethod(partial(scheduler, jobs))

    runner, report, serial = Probe(**config), [], 0
    try:
        resolved, width = bench.inspect_engine(runner, config, kind)
        require(resolved == manifest["resolved"] and width == WIDTH, "different resolved engine")
        for row in rows:
            observed = {}
            truth = row["output_ids"]
            for case in cases:
                with bench.deadline(a.timeout):
                    reply = runner.generate(input_ids=list(row["input_ids"]),
                                            sampling_params=bench.params("greedy", len(truth)))
                    state, = runner.get_server_info()["internal_states"]
                record = state["dspark_info_record"]
                snap, data = record["tree"], record["control"]
                require(data["case"] == case and data["steps"] == len(replay.schedule(row))
                        and snap["serial"] > serial and snap["rid"] == reply["meta_info"]["id"]
                        and snap["tree"] == (case not in ("native", "repeat"))
                        and snap["target_graphs"] == snap["draft_graphs"] >= data["steps"]
                        and list(reply["output_ids"]) == truth, "wrong route or forced continuation")
                serial, observed[case] = snap["serial"], data
            report.append(metrics(row, observed))
            print(json.dumps(totals(report)), flush=True)
    finally:
        runner.shutdown()
    files = [__file__, dual.__file__, engine.__file__, replay.__file__, dual.fast.__file__,
             Path(__file__).with_name("branch_tree.py"), Path(__file__).with_name("branch_kernels.py")]
    out.parent.mkdir(parents=True, exist_ok=True)
    bench.atomic_json(out, dict(schema=SCHEMA, raw_sha256=bench.sha(raw), server_sha256=bench.sha(server),
                                teacher_forced=True, timed=False, cases=cases, split="validation",
                                hardware=bench.hardware(sources), resolved=resolved, draft_sha256=draft,
                                scripts={Path(f).name: bench.sha(f) for f in files},
                                summary=totals(report), rows=report))


if __name__ == "__main__":
    main()
