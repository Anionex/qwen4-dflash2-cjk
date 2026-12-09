"""Replay a validation configuration for a separate 2 x 2 study or a single prompt."""
import argparse
from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import bench
from common import ROOT, atomic_json
from continuation_audit import nonsealed
from engine_variant import check, FLAGS, options, PATCHES, PROMPTS, sources, digest
from servers import server

OPT = ("hotpath-head", "hotpath-qsa8", "hotpath-gdn8", "hotpath-gdn4", "hotpath-gemv8",
       "hotpath-combine8", "hotpath-hc8", "dynamic", "dynamic-ready")
DEFAULTS = {"SGLANG_OPT_DFLASH_AUX_GRAPH":"0", "SGLANG_OPT_DFLASH_COMMIT_METADATA":"0"}


def configure(plan, arm, output):
    check(plan["split"] == "validation" and plan["prompts_sha256"] == PROMPTS
          and plan["prompts"] in (29,98) and plan["repeats"] == 3 and not plan["synchronous"]
          and plan["branch"] is None and plan["source"]["variant/base-python"],
          "expected a measured validation preset with overlap and three repetitions")
    patches = plan["patches"] if arm == "optimized" else []
    check(len(patches) == len(set(patches)) and all(k in OPT for k in patches),
          "unknown or repeated patch")
    flags = plan["flags"] if arm == "optimized" else DEFAULTS
    check(all(k.startswith(FLAGS) and isinstance(v, str) and "/" not in v for k,v in flags.items()),
          "bad runtime flag")
    env = flags.copy()
    if "hotpath-head" in patches:
        vocab = env["SGLANG_Q4_HOTPATH_VOCAB"]
        check(vocab.startswith("sglang-hotpath-vocab") and vocab.endswith(".json")
              and bench.sha(PATCHES/vocab) == env["SGLANG_Q4_HOTPATH_VOCAB_SHA256"],
              "draft shortlist changed")
        env["SGLANG_Q4_HOTPATH_VOCAB"] = str(PATCHES/vocab)
    cover = "SGLANG_Q4_COVER_TRACE" in env
    if cover:
        check("hotpath-qsa8" in patches and env.get("SGLANG_Q4_HOTPATH_QSA8") == "strict",
              "wrong coverage verifier")
        env["SGLANG_Q4_COVER_TRACE"] = str(output/"coverage.jsonl")
    if "dynamic" in patches:
        check(env.get("Q4_DYNAMIC_VERIFY") == "dual", "expected dual verification graphs")
        env["Q4_DYNAMIC_TRACE"] = str(output/"verify.jsonl")
    return patches, flags, env, cover


@contextmanager
def overlay(plan_path, arm, output):
    plan = bench.load(plan_path)
    patches, flags, env, cover = configure(plan, arm, output.resolve())
    with tempfile.TemporaryDirectory(prefix="q4-engine-") as work, ExitStack() as stack:
        stage = Path(work)
        ledger = sources(ROOT/"src/sglang-eval", stage, patches)
        stack.enter_context(patch.dict(os.environ))
        for k in list(os.environ):
            if k.startswith(FLAGS):
                del os.environ[k]
        os.environ.update(env)
        check(options() == flags, "runtime and selected flags differ")
        if cover:
            ledger["variant/cover_qsa.py"] = bench.sha(ROOT/"scripts/cover_qsa.py")
            if "dynamic" in patches:
                ledger["variant/cover_dynamic.py"] = bench.sha(ROOT/"scripts/cover_dynamic.py")
        if "dynamic" in patches:
            ledger["variant/dynamic_verify.py"] = bench.sha(ROOT/"scripts/dynamic_verify.py")
        ledger["variant/flags"] = digest(json.dumps(flags,sort_keys=True).encode())
        expected = plan["source"].copy()
        expected.pop("variant/runner")
        check(ledger["variant/base-python"] == expected["variant/base-python"], "base engine changed")
        if arm == "optimized":
            check(ledger == expected, "selected source or patch changed")
        ledger["study/runner"] = bench.sha(Path(__file__))
        ledger["study/preset"] = bench.sha(plan_path)
        ledger["study/patcher"] = bench.sha(ROOT/"scripts/engine_variant.py")
        check("sglang" not in sys.modules, "engine already loaded")
        directory = str(stage/"python")
        sys.path.insert(0,directory)
        stack.callback(sys.path.remove,directory)
        os.environ["PYTHONPATH"] = directory + os.pathsep + os.environ.get("PYTHONPATH","")
        os.environ["SGLANG_SRC"] = str(stage)

        def verified(module, **kwargs):
            check(Path(module.__file__).resolve().parent == stage/"python/sglang", "wrong engine module")
            return dict(ledger)

        stack.enter_context(patch.object(bench,"engine_sources",verified))
        if cover:
            import sglang
            from sglang.srt.entrypoints.engine import Engine
            if "dynamic" in patches:
                from cover_dynamic import engine_class
            else:
                from cover_qsa import engine_class
            stack.enter_context(patch.object(sglang,"Engine",engine_class(Engine)))
        yield ledger


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preset", type=Path, default=ROOT/"configs/engine-study.json")
    p.add_argument("--arm", choices=("plain","optimized"), default="optimized")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--draft", type=Path, default=Path("models/cjk"))
    p.add_argument("--mode", choices=("candidate","incoai"), default="candidate")
    p.add_argument("--split", choices=("validation","test"), default="validation")
    p.add_argument("--acceptance", type=Path, help="Directory created by freeze.py assemble")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--prompt", help="Single greedy inference with the sealed draft")
    p.add_argument("--max-new-tokens", type=int, default=128)
    a = p.parse_args()
    out = a.out/a.arm
    folder = out/a.mode
    folder.mkdir(parents=True,exist_ok=True)
    draft = Path("models/incoai") if a.mode == "incoai" else a.draft
    extra = []
    if a.split == "test":
        check(a.preset.resolve() == (ROOT/"configs/engine-study.json").resolve() and
              a.acceptance and not a.prompt and not a.prepare_only, "test requires a fixed preset and freeze")
        from freeze import read_seal, verify_manifest
        lock = a.acceptance/"freeze.json"
        proof = bench.load(lock)
        read_seal(a.draft,proof["lock_sha256"])
        prompts = a.acceptance/"test.jsonl"
        verify_manifest(proof,prompts)
        extra = ["--freeze",str(lock)]
    else:
        check(not a.acceptance,"unexpected holdout")
        prompts = ROOT/"work/pilot/prompts/validation.jsonl"
        if not a.prompt and not a.prepare_only:
            check(bench.sha(nonsealed(prompts)) == PROMPTS, "unexpected validation source")
    with overlay(a.preset,a.arm,folder) as ledger:
        if a.prepare_only:
            print(json.dumps(ledger,sort_keys=True))
            return
        if a.prompt is not None:
            import infer
            check(a.mode == "candidate","inference requires the sealed draft")
            sys.argv = ["infer.py", a.prompt,"--draft",str(draft),"--max-new-tokens",str(a.max_new_tokens)]
            infer.main()
            return
        cfg = server("candidate", draft, 32768, 8, prefill=-1,draft_backend="flashinfer")
        path = out/"servers"/(a.mode+".json")
        path.parent.mkdir(exist_ok=True)
        atomic_json(path,cfg)
        sys.argv = ["bench.py","--server",str(path),"--mode",a.mode,"--split",a.split,
                    "--out",str(out),"--prompts",str(prompts),"--phase","greedy","--prewarm-contexts",
                    "auto","--natural-eos","--max-new-tokens","128","--repeats","3",*extra]
        bench.main()
        if "variant/cover_qsa.py" in ledger:
            from cover_qsa import audit
            atomic_json(folder/"routes.json",audit(folder/"coverage.jsonl",folder/"greedy/raw.jsonl"))


if __name__ == "__main__":
    main()
