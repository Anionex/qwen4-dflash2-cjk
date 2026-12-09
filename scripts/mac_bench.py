"""Greedy Qwen4 Hybrid Q4 benchmark on one isolated Metal lane.

A new process loads each mode once per repeat. It starts each prompt with a
cold KV cache. Prompt tokenization, model startup and warmup are untimed.
Use the project Python for tokenization and --worker-python for the Mac recipes.
"""
import argparse
from collections import defaultdict
import ctypes
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import struct
import subprocess
import sys
import time

from common import LOCK, atomic_json as write, prompt_ids, read_rows, token_hash, tokenizer
from fetch import valid
from mac_report import report

BASE = "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d"
INCO = "9b707b7f542bedc150929ccaa303f1d9a86214d9ea8dabdb24f09189373881a1"
SEALED = "ce05e08abb15e9d533096846f216737268b308302c2fd13eeadcf37e8bbcd90c"
WARM = dict(id="__warmup__", lang="zh", scenario="warmup", prompt="请用五句话描述一棵老树四季的变化。")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = m
    spec.loader.exec_module(m)
    return m


def draft_layout(path):
    """Check tensor names, dtype and shape before the Metal loader packs the draft."""
    with path.open("rb") as f:
        length, = struct.unpack("<Q", f.read(8))
        if not 0 < length <= min(16 << 20, path.stat().st_size - 8):
            raise ValueError(f"bad Safetensors header: {path.name}")
        specs = json.loads(f.read(length))
    specs.pop("__metadata__", None)
    if not specs or any(v["dtype"] != "BF16" for v in specs.values()):
        raise ValueError("expected a raw BF16 draft")
    return {name: spec["shape"] for name, spec in specs.items()}


def kernel_profile(recipe, binary):
    manifest = recipe / "kernel.json"
    if not manifest.exists():
        return dict(profile="default", stage_expert_tiles=False, lookup=True)
    cfg = json.loads(manifest.read_text())
    if (cfg["binary_sha256"] != sha(binary)
            or cfg["builder_sha256"] != sha(Path(__file__).with_name("mac_kernel.py"))):
        raise ValueError("unexpected Mac profile binary or builder")
    return cfg


def sample(rows, per_lang):
    """Choose equal counts by language, cycling scenarios, before seeing any outputs."""
    if not rows or any(not isinstance(r.get(k), str) or not r[k].strip()
                       for r in rows for k in ("id", "lang", "scenario", "prompt")):
        raise ValueError("empty or malformed prompt")
    if len({r["id"] for r in rows}) != len(rows) or any(r["id"] == WARM["id"] for r in rows):
        raise ValueError("missing or duplicate prompt IDs")
    if not per_lang:
        return rows
    def key(s):
        return hashlib.sha256(("q4-mac-v1/" + str(s)).encode()).digest()
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        groups[row["lang"]][row["scenario"]].append(row)
    if set(groups) != {"zh", "ja", "ko", "en", "code"}:
        raise ValueError("expected exactly five strata")
    selected = []
    for lang, strata in sorted(groups.items()):
        buckets = [sorted(strata[k], key=lambda r: key(r["id"])) for k in sorted(strata, key=key)]
        ordered = [bucket[i] for i in range(max(map(len, buckets))) for bucket in buckets if i < len(bucket)]
        if len(ordered) < per_lang:
            raise ValueError(f"not enough {lang} prompts")
        selected.extend(ordered[:per_lang])
    return sorted(selected, key=lambda r: key(r["id"]))


def bundle(folder, weights, draft):
    folder.mkdir()
    (folder / "config.json").symlink_to(weights / "config.json")
    (folder / "target").mkdir()
    for f in sorted(weights.glob("*.safetensors")):
        (folder / "target" / f.name).symlink_to(f)
    (folder / "draft").mkdir()
    for name in ("config.json", "model.safetensors"):
        (folder / "draft" / name).symlink_to(draft / name)
    write(folder / "model.json", dict(version=1, family="Qwen4-35B-A3B", model="Qwen4-35B-A3B-Hybrid-Q4-MLX",
                                     target_format="mlx-affine", vision_format="none", quantizable_weights=False))


def worker(args):
    recipe, batch, prompt_list, limit, depth, experts = args
    recipe, batch = Path(recipe), Path(batch)
    exp = recipe / "native-mtp-batch"
    parent, child = socket.socketpair()
    cmd = [exp/"build/splash-mtp", recipe/"splash-subset/build/splash.metallib",
           batch/"model", prompt_list, batch, limit, experts, depth]
    os.environ["SPLASH_MTP_FD"] = str(child.fileno())
    with parent, child, subprocess.Popen(cmd, pass_fds=(child.fileno(),)) as proc:
        child.close()
        try:
            if int(depth) > 0:
                if parent.recv(1) != b"I":
                    raise RuntimeError("MTP handshake failed")
                module(exp / "head.py").serve(parent, ready=True)
            if proc.wait():
                raise RuntimeError(f"Metal worker exited {proc.returncode}")
        finally:
            if proc.poll() is None:
                proc.terminate()


def pressure():
    level, swap = subprocess.check_output(["sysctl", "-n", "kern.memorystatus_vm_pressure_level",
                                           "vm.swapusage"], text=True).splitlines()
    vm = subprocess.check_output(["vm_stat"], text=True)
    page = int(re.search(r"page size of (\d+)", vm)[1])
    pages = sum(int(re.search("^Pages " + k + r":\s+(\d+)", vm, re.M)[1])
                for k in ("free", "inactive", "speculative"))
    return int(level), float(re.search(r"used = ([0-9.]+)M", swap)[1]), page * pages / (1 << 30)


def monitored(command, env, log, timeout):
    # Inspect only this process group. Existing model services stay untouched.
    libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
    level, swap0, free = pressure()
    if level != 1 or free < 8:
        raise RuntimeError(f"memory pressure {level}, free + reclaimable {free:.2f} GiB")
    peak = 0
    start = time.monotonic()
    with log.open("w") as sink:
        proc = subprocess.Popen(command, env=env, start_new_session=True, stdout=sink, stderr=subprocess.STDOUT)
        try:
            while proc.poll() is None:
                if time.monotonic() - start > timeout:
                    raise TimeoutError(log)
                total = 0
                group = subprocess.check_output(["ps", "-axo", "pid=,pgid="], text=True)
                for line in group.splitlines():
                    pid, pgid = map(int, line.split())
                    if pgid == proc.pid:
                        info = (ctypes.c_uint64 * 12)()
                        if libproc.proc_pid_rusage(pid, 0, ctypes.byref(info)) == 0:
                            total += info[9]
                peak = max(peak, total)
                level, swap, free = pressure()
                if level > 1 or swap - swap0 > 512 or free < 4 or peak > 26 * 2**30:
                    raise RuntimeError(f"memory stop {level=} {swap=} {free=} {peak=}")
                time.sleep(.5)
            if proc.returncode:
                raise RuntimeError(f"benchmark failed ({proc.returncode}), see {log}")
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
    return dict(wall_s=time.monotonic() - start, peak_group_footprint_bytes=peak)


def collect(batch, prompts, mode, trial, limit, audit):
    chunks = re.split(r"^request=(\d+)$", (batch/"trial.log").read_text(), flags=re.M)
    if len(chunks) != 2 * len(prompts) + 1:
        raise ValueError(f"{mode} incomplete log")
    results = []
    for i, prompt in enumerate(prompts):
        idx, part = chunks[2*i+1:2*i+3]
        line, = re.findall(r"^e2e_s=.*$", part, flags=re.M)
        stats = {k: (float(v) if "." in v else int(v)) for k, v in (x.split("=") for x in line.split())}
        output = list(map(int, (batch/f"{i}.ids").read_text().split()))
        n, steps, proposed, accepted = (stats[k] for k in ("output", "cycles", "proposed", "accepted"))
        if (int(idx) != i or stats["prompt"] != len(prompt["input_ids"]) or not 0 < len(output) == n <= limit
                or (n != limit and output[-1] not in (248044, 248046)) or not 0 <= accepted <= proposed
                or n - accepted - steps not in (0, 1) or stats["e2e_s"] <= 0
                or not all(math.isfinite(stats[k]) and stats[k] >= 0
                           for k in ("prefill_s", "decode_s", "head_prefill_s", "e2e_s"))
                or any(not 0 <= t < 248320 for t in output)):
            raise ValueError(f"inconsistent {mode} request {i}: {stats} last token {output[-1:]}")
        depth = {"ar": 0, "mtp": 2, "original": 7, "incoai": 7, "tc": 7, "onpolicy": 7, "cjk": 7}[mode]
        if (proposed > depth * steps or (not depth and steps != n-1)
                or (depth and n > 2 and not proposed)
                or (n > 1 and (stats["head_prefill_s"] > 0) != (mode == "mtp"))):
            raise ValueError(f"{mode} proposal count {proposed} in {steps} steps")
        scores = [dict(pos=int(p), token=int(t), score=float(s), runner=int(r), runner_score=float(b))
                  for p, t, s, r, b in re.findall(r"^audit pos=(\d+) id=(\d+) score=(\S+) runner=(\d+) runner_score=(\S+)", part, re.M)]
        if audit and ([s["token"] for s in scores[:n-1]] != output[1:]
                      or any(s["pos"] != stats["prompt"] + j for j, s in enumerate(scores, 1))
                      or len(scores) not in (n-1, n) or any(not math.isfinite(s["score"])
                          or not math.isfinite(s["runner_score"]) or s["score"] < s["runner_score"] for s in scores)):
            raise ValueError(f"greedy score trace mismatch for {mode} request {i}")
        if not audit and scores:
            raise ValueError("timing contaminated by audit")
        if i == 0:
            continue
        row = {k: prompt[k] for k in ("id", "lang", "scenario", "input_sha256")}
        row.update(mode=mode, trial=trial, output_ids=output,
                   output_sha256=token_hash(output),
                   **stats, e2e_tps=n/stats["e2e_s"], al=n/steps if steps and mode != "ar" else None)
        if audit:
            row["greedy_audit"] = scores
        results.append(row)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--teacher", required=True, type=Path, help="locked tokenizer files only")
    parser.add_argument("--worker-python", default=sys.executable, help="Python with MLX and Mac recipe dependencies")
    parser.add_argument("--original", required=True, type=Path)
    parser.add_argument("--incoai", required=True, type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--tc", type=Path, help="supplement only, locked Traditional Chinese draft")
    parser.add_argument("--onpolicy", type=Path, help="supplement only, locked Japanese/English draft")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--tokens", default=128, type=int)
    parser.add_argument("--context", default=4096, type=int)
    parser.add_argument("--expert-memory", default="6G")
    parser.add_argument("--repeats", default=3, type=int)
    parser.add_argument("--per-lang", default=0, type=int)
    parser.add_argument("--timeout", type=int, default=1500, help="seconds per mode per trial")
    parser.add_argument("--final", action="store_true", help="enforce the preregistered Mac protocol and sealed hash")
    parser.add_argument("--audit", action="store_true", help="record all retained greedy row maxima, untimed")
    args = parser.parse_args()
    if not (2 <= args.tokens <= 2048 and 2048 <= args.context <= 32768 and args.repeats > 0
            and args.per_lang >= 0 and args.timeout > 0):
        parser.error("invalid benchmark limits")
    weights, recipe, out = (x.expanduser().resolve() for x in (args.weights, args.recipe, args.out))
    binary = recipe / "native-mtp-batch/build/splash-mtp"
    kernel = kernel_profile(recipe, binary)
    if args.final and kernel["profile"] != "linear":
        parser.error("the preregistered final protocol requires the linear kernel profile")
    if bool(args.tc) != bool(args.onpolicy) or (args.tc and args.final):
        parser.error("use --tc and --onpolicy together outside the five-mode primary test")
    import freeze
    independent = freeze.commitments("independent")["original"]["sha256"]
    if args.final:
        if not args.candidate:
            parser.error("a sealed candidate is required")
        seal = freeze.read_seal(args.candidate)
        committed = seal["sources"]["original"]["sha256"]
        quota = 10 if seal.get("panel") == "independent" else 12
    input_hash = sha(args.input)
    if args.final != (input_hash in {SEALED, independent}) or (args.final and input_hash != committed):
        parser.error("the sealed input requires --final and the preregistered file hash")
    if args.final and (args.audit or args.per_lang != quota or args.tokens != 128
                       or args.repeats != 3 or args.context != 4096 or args.expert_memory != "6G"):
        parser.error(f"the final run requires {quota} prompts per language, 128 tokens, 4096 context, 6G experts and three timed trials")
    prompts = sample(list(read_rows(args.input)), args.per_lang)
    modes = ["ar", "mtp", "original", "incoai"]
    paths = dict(original=args.original.resolve(), incoai=args.incoai.resolve())
    if args.tc:
        modes.extend(["tc", "onpolicy"])
        paths.update(tc=args.tc.resolve(), onpolicy=args.onpolicy.resolve())
    if args.candidate:
        modes.append("cjk")
        paths["cjk"] = args.candidate.resolve()
    hashes = {k: sha(v/"model.safetensors") for k, v in paths.items()}
    if hashes["original"] != BASE or hashes["incoai"] != INCO or len(set(hashes.values())) != len(hashes):
        raise ValueError("draft hash mismatch or duplicate draft")
    layout = draft_layout(paths["original"]/"model.safetensors")
    for name, folder in paths.items():
        if name != "cjk":
            files = LOCK[name]["files"]
            if (hashes[name] != files["model.safetensors"]["sha256"]
                    or not valid(folder/"config.json", files["config.json"])):
                raise ValueError(f"{name} mismatched pinned draft or config")
        if draft_layout(folder/"model.safetensors") != layout:
            raise ValueError(f"{name} is incompatible with the DFlash2 tensor layout")
    expected = json.loads((recipe/"sources/merged-sha256.json").read_text())
    if set(expected) != {p.name for p in weights.glob("*.safetensors")}:
        raise ValueError("expected the standard Hybrid Q4 shards")
    out.mkdir(exist_ok=True, parents=True)
    # Hash every target file once. Invalidate the cache on any stat change.
    stamp = {k: [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]
             for k in expected for s in [(weights/k).stat()]}
    cached = out / "target-check.json"
    target = dict(stat=stamp, sha256=expected)
    if not cached.exists() or json.loads(cached.read_text()) != target:
        for name, digest in expected.items():
            if sha(weights/name) != digest:
                raise ValueError(f"wrong Hybrid Q4 shard: {name}")
        write(cached, target)
    # Exit the tokenizer process before the Metal worker allocates unified memory.
    encoded = subprocess.run([sys.executable, "-B", Path(__file__).resolve(), "_tokenize", args.teacher],
                             input=json.dumps([r["prompt"] for r in [WARM, *prompts]]), text=True,
                             stdout=subprocess.PIPE, check=True, timeout=180)
    items = []
    for row, ids in zip([WARM, *prompts], json.loads(encoded.stdout), strict=True):
        if len(ids) + args.tokens > args.context:
            raise ValueError(f'prompt {row["id"]} exceeds fixed context')
        items.append(dict(id=row["id"], lang=row["lang"], scenario=row["scenario"], input_ids=ids,
                          input_sha256=token_hash(ids)))
    plan = dict(engine="Splash", kernel=kernel, splash="150a5c52b1a89f6ed398ca2079a477daf7ca993f",
                recipe="c63af32d569bd939d978d2099561d096672ef228", binary_sha256=sha(binary),
                metal_sha256=sha(recipe/"splash-subset/build/splash.metallib"),
                hardware=subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
                os_version=subprocess.check_output(["sw_vers", "-productVersion"], text=True).strip(),
                target_sha256=expected, target_config_sha256=sha(weights/"config.json"),
                tokenizer_revision=LOCK["teacher"]["revision"], reasoning_effort="off",
                tokenizer={k:sha(args.teacher/k) for k in ("tokenization_qwen4.py", "encoding_qwen4.py",
                                                          "tokenizer_config.json", "tiktoken.model")},
                draft_revisions={k: LOCK[k]["revision"] for k in paths if k != "cjk"},
                drafts=hashes, draft_config_sha256={k: sha(p/"config.json") for k, p in paths.items()},
                target="Qwen4-35B-A3B-Hybrid-Q4-MLX", draft_loading="BF16 checkpoint with Q8_0 projected weights",
                temperature=0, thinking=False, concurrency=1, context=args.context, kv="int8", state="fp32",
                expert_memory=args.expert_memory, ple_memory="32M", repeats=args.repeats, max_tokens=args.tokens,
                per_lang=args.per_lang, audit=args.audit, modes=modes, mtp_depth=2, verify_rows="all",
                final=args.final, input_sha256=input_hash, prompt_hashes=[r["input_sha256"] for r in items],
                runner_sha256=sha(Path(__file__)), build_sha256=sha(Path(__file__).with_name("mac_build.py")),
                head_sha256=sha(recipe/"native-mtp-batch/head.py"), common_sha256=sha(Path(__file__).with_name("common.py")))
    if (out/"plan.json").exists() and json.loads((out/"plan.json").read_text()) != plan:
        raise ValueError("plan changed, choose a new output directory")
    write(out/"plan.json", plan)
    write(out/"inputs.json", items)
    for i, item in enumerate(items):
        (out / f"p{i}").write_bytes(struct.pack(f'<{len(item["input_ids"])}I', *item["input_ids"]))
    batches = []
    for trial in range(1, args.repeats+1):
        order = modes if trial % 2 else modes[::-1]
        if trial > 2:
            shift = trial // 2 % len(modes)
            order = order[shift:] + order[:shift]
        for mode in order:
            batches.append((trial, mode))
    results = []
    for trial, mode in batches:
        label = f"{trial:02}-{mode}"
        done = out / (label + ".json")
        if done.exists():
            current = json.loads(done.read_text())
            if len(current["rows"]) != len(prompts):
                raise ValueError("incomplete saved trial")
            results.extend(current["rows"])
            continue
        print("starting", label, time.strftime("%FT%T%z"), flush=True)
        folder = out / f"{label}-{time.time_ns()}"
        folder.mkdir()
        bundle(folder/"model", weights, paths.get(mode, paths["original"]))
        depth = {"ar": 0, "mtp": 2}.get(mode, -1)
        indices = list(range(1, len(items)))
        if trial % 2 == 0:
            indices.reverse()
        indices.insert(0, 0)
        listing = folder / "list"
        listing.write_text("".join(str(out / f"p{i}") + "\n" for i in indices))
        env = {k: v for k, v in os.environ.items() if not k.startswith("SPLASH_")}
        env.update(MAC_CONTEXT=str(args.context), QWEN4_MODEL=str(weights), PYTHONDONTWRITEBYTECODE="1",
                   SPLASH_QWEN4_SHADER_DIR=str(recipe/"decode-profile/strata-mapped/shaders"), SPLASH_MTP_FUSED="1")
        if args.audit:
            env["SPLASH_MTP_AUDIT"] = "1"
        command = [args.worker_python, "-B", Path(__file__).resolve(), "_worker", recipe, folder, listing,
                   str(args.tokens), str(depth), args.expert_memory]
        meta = monitored(command, env, folder/"trial.log", args.timeout)
        rows = collect(folder, [items[i] for i in indices], mode, trial, args.tokens, args.audit)
        write(done, dict(rows=rows, **meta))
        results.extend(rows)
        print(f"{label} {len(rows)} prompts, {meta['wall_s']:.2f} s, peak {meta['peak_group_footprint_bytes']/2**30:.2f} GiB", flush=True)
    (out/"raw.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in results))
    summary = report(results, audit=args.audit)
    write(out/"summary.json", summary)
    print("output differences vs AR:", len(summary["greedy_differences_vs_ar"]), flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["_worker"]:
        worker(sys.argv[2:])
    elif sys.argv[1:2] == ["_tokenize"]:
        tok = tokenizer(sys.argv[2])
        print(json.dumps([prompt_ids(tok, text) for text in json.load(sys.stdin)]))
    else:
        main()
