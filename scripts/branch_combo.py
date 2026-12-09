"""Run the frozen 65,536-row proposal head with the dual-graph greedy verifier.

Pass --backend pages|dual and the usual branch_tree_bench.py arguments.
Use --prepare-only to check the isolated Python tree without importing SGLang.
See docs/branch-combo.md for the reusable engine and request audit.
"""
import argparse
from contextlib import contextmanager
from functools import partial
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import torch

import bench
import branch_dual as dual
import branch_engine as engine
import branch_pages as pages
from branch_runtime import WIDTH, require
from branch_tree import POLICIES
from continuation_audit import nonsealed
import engine_variant as variant


BACKENDS = {"pages": pages, "dual": dual}
VOCAB = variant.PATCHES/"sglang-hotpath-vocab65536.json"
VOCAB_SHA = "6087f2d0b02f0173d64bb8b1dab2f44c6b4c41b91ed4c407876cfe9c5a1a406a"
HEAD = "speculative/dflash_candidate_topk.py"
HEAD_SHA = "664ca73cfe6f92ed3f800b769c047c27ea74c5cfa95cdccdaf1b542fd63353ad"
FLAG = "SGLANG_Q4_HOTPATH_VOCAB"
BASE = bench.ROOT/"src/sglang-eval"


def inventory(base, stage):
    """Keep the ordinary target ledger directly comparable by branch_replay."""
    original = bench.engine_sources(SimpleNamespace(__file__=base/"python/sglang/__init__.py"),
                                    require_dmtp=True, require_qsa=True)
    changed = variant.sources(base, stage, ["hotpath-head"])
    require(HEAD not in original and changed.get(HEAD) == HEAD_SHA
            and {k: v for k, v in changed.items() if k != HEAD and not k.startswith("variant/")} == original,
            "the isolated proposal patch changed the target inventory")
    extra = {k: v for k, v in changed.items() if k not in original}
    extra.update({VOCAB.name: VOCAB_SHA, "branch_combo.py": bench.sha(__file__),
                  "engine_variant.py": bench.sha(variant.__file__),
                  "variant/flags": variant.digest(json.dumps(variant.options(), sort_keys=True).encode())})
    return {**original, **{"tree/"+k: v for k, v in extra.items()}}


@contextmanager
def isolated(base=BASE):
    """Enter once in a fresh process. Keep this context alive until engine.shutdown()."""
    require("sglang" not in sys.modules, "enter isolated() before importing sglang")
    require(bench.sha(VOCAB) == VOCAB_SHA and bench.load(VOCAB)["teacher_revision"]
            == bench.LOCK["teacher"]["revision"], "unexpected proposal vocabulary or teacher")
    require(not any(k.startswith(("Q4_DYNAMIC_", "SGLANG_Q4_")) and v
                    for k, v in os.environ.items() if k not in (FLAG, FLAG+"_SHA256"))
            and not os.getenv("Q4_CJK_TAPS"), "remove unrelated experiment flags")
    base = nonsealed(Path(base))
    with tempfile.TemporaryDirectory(prefix="q4-tree-head-") as tmp:
        stage = Path(tmp).resolve()
        python = str(stage/"python")
        env = {FLAG: str(VOCAB), FLAG+"_SHA256": VOCAB_SHA, "SGLANG_SRC": str(stage),
               "PYTHONPATH": os.pathsep.join(filter(None, (python, os.getenv("PYTHONPATH"))))}
        with patch.dict(os.environ, env):
            ledger = inventory(base, stage)

            def verified(module, **kwargs):
                root = Path(module.__file__).resolve().parent
                require(root == stage/"python/sglang" and bench.sha(root/"srt"/HEAD) == HEAD_SHA,
                        "the imported module is outside the isolated proposal build")
                return dict(ledger)

            sys.path.insert(0, python)
            try:
                yield verified
            finally:
                sys.path.remove(python)


def observe(ctx, topk, backend):
    """Witness the actual projection at graph construction. No per-token GPU work."""
    require(topk._Q4_VOCAB == str(VOCAB) and bench.sha(topk.__file__) == HEAD_SHA
            and os.environ.get(FLAG+"_SHA256") == VOCAB_SHA, "unexpected scheduler proposal module")
    project, snapshot = topk._project_candidate_logits, ctx.snapshot
    calls = [0, 0]

    def track(hidden, lm_head, *, num_org, use_quant_head):
        require(not use_quant_head and num_org == 65536 and hidden.shape == (7, 2048)
                and lm_head.weight.shape == (65536, 2048)
                and hidden.dtype == lm_head.weight.dtype == torch.bfloat16,
                "proposal head was bypassed or changed")
        logits = project(hidden, lm_head, num_org=num_org, use_quant_head=use_quant_head)
        require(logits.shape == (7, num_org), "wrong proposal logits")
        calls[int(torch.cuda.is_current_stream_capturing())] += 1
        return logits

    def read():
        require(min(calls) > 0, "missing eager warmup or captured shortlist projection")
        return dict(snapshot(), head=dict(backend=backend, sha256=VOCAB_SHA, rows=65536,
                                          warmup=calls[0], captures=calls[1]))

    topk._project_candidate_logits = track
    ctx.snapshot = read


def scheduler(backend, policy, *args, **kwargs):
    original = engine.install_worker

    def install(*a, **kw):
        from sglang.srt.speculative import dflash_candidate_topk
        ctx = original(*a, **kw)
        observe(ctx, dflash_candidate_topk, backend)
        return ctx

    with patch.object(engine, "install_worker", install):
        return BACKENDS[backend].scheduler(policy, *args, **kwargs)


def engine_class(base, policy="mass7", *, backend="pages"):
    """Construct inside isolated() using sglang.srt.entrypoints.engine.Engine as base."""
    require(backend in BACKENDS and policy in POLICIES, "unknown tree backend or policy")

    class ComboEngine(base):
        run_scheduler_process_func = staticmethod(partial(scheduler, backend, policy))

        def __init__(self, **cfg):
            require(os.getenv(FLAG) == str(VOCAB) and os.getenv(FLAG+"_SHA256") == VOCAB_SHA,
                    "create the engine inside isolated()")
            required = dict(speculative_algorithm="DFLASH", max_running_requests=1, tp_size=1,
                            cuda_graph_max_bs_decode=1, disable_radix_cache=True,
                            disable_prefill_cuda_graph=True, chunked_prefill_size=-1,
                            dtype="bfloat16", kv_cache_dtype="bf16", qsa_indexer_dtype="bfloat16",
                            speculative_use_block_verification=True, speculative_draft_kv_cache_dtype="bf16")
            require(all(cfg.get(k) == v for k, v in required.items()) and cfg.get("pp_size", 1) == 1
                    and 0 < cfg["context_length"] <= min(32768, cfg["max_prefill_tokens"])
                    and bench.dflash_width(cfg) == WIDTH and not any(cfg.get(k) for k in (
                        "disable_cuda_graph", "allow_auto_truncate", "enable_linear_replayssm_spec")),
                    "use the uncached TP1 BS1 BF16 width-eight full-prefill configuration")
            self._combo_serial = 0
            super().__init__(**cfg)

        def audit(self, reply, prompt_length, sampling_params):
            """Read immediately after one synchronous generate call, outside its timing."""
            state, = self.get_server_info()["internal_states"]
            snap = state["dspark_info_record"]["tree"]
            row = dict(meta=reply["meta_info"], output_ids=reply["output_ids"],
                       input_tokens=prompt_length, params=sampling_params)
            stats = counters(snap, row, policy, backend=backend)
            require(stats["serial"] > self._combo_serial, "stale request snapshot")
            result = dict(head=snap["head"], tree=stats, counts=bench.check_counts(row, WIDTH))
            self._combo_serial = stats["serial"]
            return result

    return ComboEngine


def counters(snap, row, policy, *, backend, standard=dual.counters):
    head = snap["head"]
    require(head["backend"] == backend and head["sha256"] == VOCAB_SHA and head["rows"] == 65536
            and min(head["captures"], head["warmup"]) > 0, "missing proposal capture evidence")
    stats = standard(snap, row, policy)
    stats["shortlist_graphs_launched"] = stats["draft_graphs_launched"]
    return stats


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--backend", choices=BACKENDS, default="pages")
    p.add_argument("--policy", choices=POLICIES, default="mass7")
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--prepare-only", action="store_true")
    opts, rest = p.parse_known_args(argv)
    module = BACKENDS[opts.backend]
    with isolated(opts.base) as verified:
        if opts.prepare_only:
            require(not rest, "--prepare-only takes no benchmark arguments")
            root = Path(os.environ["SGLANG_SRC"])/"python/sglang"
            print(json.dumps(verified(SimpleNamespace(__file__=root/"__init__.py")), sort_keys=True))
            return
        with (patch.object(bench, "engine_sources", verified),
              patch.object(module, "engine_class", partial(engine_class, backend=opts.backend)),
              patch.object(dual, "counters", partial(counters, backend=opts.backend))):
            module.main(["--policy", opts.policy, *rest])


if __name__ == "__main__":
    main()
