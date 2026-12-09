"""Run optional engine patches on an isolated copy of the fixed validation runtime."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import bench
from common import ROOT, atomic_json, read_rows
from continuation_audit import nonsealed
from select_online import PROMPTS
from servers import server

PATCHES = ROOT / "patches"
FLAGS = ("Q4_DYNAMIC_", "SGLANG_Q4_", "SGLANG_OPT_DFLASH_", "SGLANG_RAGGED_VERIFY_MODE",
         "SGLANG_DISABLE_DFLASH2_FUSED_SELECT")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def apply(stage, patch):
    lock = bench.load(patch.with_suffix(".json"))
    from patch_dmtp import manifest
    check(lock["engine"] == manifest()["engine"] and bench.sha(patch) == lock["patch_sha256"],
          "unrecognized engine or patch")
    for path in [*lock["files"], *lock.get("dependencies", {})]:
        check(path.startswith("python/sglang/") and ".." not in Path(path).parts
              and (stage/path).is_file() and not (stage/path).is_symlink(), "bad patch target")
    for path, value in lock.get("dependencies", {}).items():
        check(bench.sha(stage/path) == value, f"unexpected dependency {path}")
    for path, value in lock["files"].items():
        check(bench.sha(stage/path) == value["before"], f"unexpected starting file {path}")
    subprocess.run(["git", "apply", "--no-index", "--whitespace=nowarn", "-"], cwd=stage,
                   input=patch.read_bytes(), check=True,
                   env=dict(os.environ, GIT_CEILING_DIRECTORIES=str(stage.parent)))
    for path, value in lock["files"].items():
        check(bench.sha(stage/path) == value["after"], f"patch output mismatch {path}")
        compile((stage/path).read_bytes(), path, "exec")
    return lock


def sources(base, stage, patches):
    from patch_dmtp import verify
    from patch_qsa import verify as verify_qsa
    verify(base)
    verify_qsa(base)
    original = bench.engine_sources(SimpleNamespace(__file__=base/"python/sglang/__init__.py"),
                                    require_dmtp=True, require_qsa=True)
    shutil.copytree(base/"python", stage/"python", symlinks=True, ignore=shutil.ignore_patterns(
        "__pycache__", "*.pyc", ".git", ".venv", "*.egg-info"))
    locks = {name: apply(stage, PATCHES/f"sglang-{name}.patch") for name in patches}
    changed = {k: item["after"] for lock in locks.values() for k, item in lock["files"].items()}
    def inventory(root):
        return {str(p.relative_to(root)): bench.sha(p) for p in (root/"python/sglang").rglob("*.py")}
    before = inventory(base)
    check(inventory(stage) == before | changed, "unexpected changes outside the patch inventory")
    ledger = {**original, **{k.removeprefix("python/sglang/srt/"): v for k, v in changed.items()}}
    ledger["variant/base-python"] = digest(json.dumps(before, sort_keys=True).encode())
    for name, lock in locks.items():
        ledger["variant/" + name] = lock["patch_sha256"]
    return ledger


def options():
    values = {}
    for key, value in sorted(os.environ.items()):
        if key.startswith(FLAGS):
            if key.endswith("_TRACE"):
                value = "enabled" if value else "disabled"
            elif key.endswith("_VOCAB"):
                check(bench.sha(Path(value)) == os.getenv(key + "_SHA256"), "wrong shortlist")
                value = Path(value).name
            elif "/" in value:
                raise ValueError("unexpected path in variant flags")
            values[key] = value
    return values


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=ROOT/"src/sglang-eval")
    p.add_argument("--patch", choices=("dynamic", "dynamic-ready", "hotpath-qsa8", "hotpath-head",
                                        "hotpath-hc8", "hotpath-gdn8", "hotpath-gdn4",
                                        "hotpath-gemv8", "hotpath-combine8"),
                   action="append", default=[])
    p.add_argument("--full-cover", action="store_true",
                   help="capture a second linear target graph for fully covered QSA requests")
    p.add_argument("--branch", choices=("both", "recover", "ngram", "control"))
    p.add_argument("--mode", default="MixEarly")
    p.add_argument("--draft", type=Path, default=Path("work/blends/CE-Early100/serving"))
    p.add_argument("--prompts", type=Path, default=Path("work/pilot/prompts/validation.jsonl"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--synchronous", action="store_true")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--limit", type=int, default=29, help="Chinese validation prompts in ledger order")
    p.add_argument("--all-languages", action="store_true")
    p.add_argument("--prepare-only", action="store_true")
    a = p.parse_args()
    for path in (a.draft, a.out, a.prompts, a.base):
        nonsealed(path)
    check(bench.sha(a.prompts) == PROMPTS, "expected the registered validation source")
    check(1 <= a.limit <= 29 and a.repeats >= 1 and len(set(a.patch)) == len(a.patch),
          "invalid validation grid or repeated patch")
    ids = [r["id"] for r in read_rows(a.prompts) if r["lang"] == "zh"]
    check(len(set(ids)) == len(ids) == 29, "incorrect Chinese validation inventory")
    check("dynamic-ready" not in a.patch or ("dynamic" in a.patch and
          a.patch.index("dynamic") < a.patch.index("dynamic-ready")), "apply dynamic before dynamic-ready")
    check("hotpath-gdn4" not in a.patch or ("hotpath-gdn8" in a.patch and
          a.patch.index("hotpath-gdn8") < a.patch.index("hotpath-gdn4")), "apply gdn8 before gdn4")
    if a.full_cover:
        check("hotpath-qsa8" in a.patch and os.getenv("SGLANG_Q4_HOTPATH_QSA8") == "strict"
              and not a.branch, "full coverage requires the strict linear QSA8 kernel")
        check("dynamic" not in a.patch or os.getenv("Q4_DYNAMIC_VERIFY") == "dual",
              "adaptive coverage requires dual verification")
        os.environ["SGLANG_Q4_COVER_TRACE"] = str(a.out.resolve()/"coverage.jsonl")
    a.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="q4-variant-") as td:
        stage = Path(td)
        ledger = sources(a.base.resolve(), stage, a.patch)
        flags = options()
        check(not os.getenv("Q4_DYNAMIC_VERIFY") or "dynamic" in a.patch, "missing dynamic patch")
        check(not os.getenv("SGLANG_Q4_HOTPATH_VOCAB") or "hotpath-head" in a.patch, "missing shortlist")
        check(not os.getenv("SGLANG_Q4_HOTPATH_QSA8") or "hotpath-qsa8" in a.patch, "missing QSA patch")
        check(not os.getenv("SGLANG_Q4_HOTPATH_HC8") or "hotpath-hc8" in a.patch, "missing HC patch")
        if "dynamic" in a.patch:
            ledger["variant/dynamic_verify.py"] = bench.sha(ROOT/"scripts/dynamic_verify.py")
        if a.full_cover:
            ledger["variant/cover_qsa.py"] = bench.sha(ROOT/"scripts/cover_qsa.py")
            if "dynamic" in a.patch:
                ledger["variant/cover_dynamic.py"] = bench.sha(ROOT/"scripts/cover_dynamic.py")
        ledger["variant/flags"] = digest(json.dumps(flags, sort_keys=True).encode())
        ledger["variant/runner"] = bench.sha(Path(__file__))
        meta = dict(patches=a.patch, flags=flags, branch=a.branch, source=ledger,
                    split="validation", prompts_sha256=PROMPTS, mode=a.mode,
                    prompts=98 if a.all_languages else a.limit, repeats=a.repeats,
                    synchronous=a.synchronous)
        proof = a.out / ("variant-" + a.mode + ".json")
        check(not proof.exists() or bench.load(proof) == meta, "changed experiment identity")
        atomic_json(proof, meta)
        if a.prepare_only:
            print(json.dumps(meta))
            return
        check("sglang" not in sys.modules, "engine imported before isolation")
        sys.path.insert(0, str(stage/"python"))
        os.environ["PYTHONPATH"] = str(stage/"python") + os.pathsep + os.environ.get("PYTHONPATH", "")
        os.environ["SGLANG_SRC"] = str(stage)
        cfg = server("candidate", a.draft, 32768, 8, prefill=-1, draft_backend="flashinfer",
                     synchronous=a.synchronous)
        cfgpath = a.out/"servers"/(a.mode+".json")
        cfgpath.parent.mkdir(exist_ok=True)
        atomic_json(cfgpath, cfg)
        def verified(module, **kwargs):
            check(Path(module.__file__).resolve().parent == stage/"python/sglang",
                  "wrong Python module imported")
            return dict(ledger)
        bench.engine_sources = verified
        sys.argv = ["bench.py", "--server", str(cfgpath), "--mode", a.mode, "--split", "validation",
                    "--out", str(a.out), "--prompts", str(a.prompts), "--phase", "greedy",
                    "--prewarm-contexts", "auto", "--natural-eos", "--max-new-tokens", "128",
                    "--repeats", str(a.repeats)]
        if not a.all_languages:
            sys.argv.extend(["--ids", ",".join(ids[:a.limit])])
        if a.branch:
            import branch_bench
            branch_bench.main(["--policy", a.branch, *sys.argv[1:]])
        elif a.full_cover:
            import sglang
            from sglang.srt.entrypoints.engine import Engine
            if "dynamic" in a.patch:
                from cover_dynamic import engine_class
            else:
                from cover_qsa import engine_class
            from unittest.mock import patch
            with patch.object(sglang, "Engine", engine_class(Engine)):
                bench.main()
        else:
            bench.main()


if __name__ == "__main__":
    main()
