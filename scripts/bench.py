"""One SGLang Engine, one mode, deterministic prompt order and durable per-call evidence."""
import argparse
import contextlib
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import time
import uuid

from common import DMTP_MODES, LOCK, ROOT, atomic_json, prompt_ids, read_rows, token_hash, tokenizer
from fetch import valid

PHASES = ("greedy", "sample", "distribution")
EOS = frozenset((248046, 248044))  # pinned teacher generation_config.json
COUNTERS = ("spec_verify_ct", "spec_num_correct_drafts", "spec_num_proposed_drafts",
            "spec_accept_length", "spec_accept_rate", "spec_correct_drafts_histogram")
WARMUP = "请简要说明潮汐变化的原因，并给出一个生活中的例子。"
PREWARM_SOURCE = ROOT / "data/probe32k_safe.jsonl"
PREWARM_SHA = "93f5a8d621025888e439c51c2431e384080cb0964a38fbcdc8bb34abee81c035"
PREWARM_LENGTHS = (320, 768, 1536, 2304, 4096, 4224, 4864, 8448, 32636)
PREWARM_LIMIT = 9
PROBES = [
    {"id": "probe-zh", "lang": "zh", "scenario": "distribution",
     "prompt": "写一句小说的开头。直接写第一句话，不要解释。"},
    {"id": "probe-en", "lang": "en", "scenario": "distribution",
     "prompt": "Begin a short story in a city at night. Write just the opening sentence."},
]
FIXED = dict(context_length=4096, max_running_requests=1, disable_radix_cache=True,
             random_seed=42, tp_size=1)
FIELDS = tuple(FIXED) + (
    "version", "dtype", "quantization", "kv_cache_dtype", "attention_backend",
    "max_total_tokens", "chunked_prefill_size", "max_prefill_tokens", "json_model_override_args",
    "qsa_indexer_dtype", "disable_prefill_cuda_graph",
    "moe_runner_backend", "linear_attn_prefill_backend", "linear_attn_decode_backend", "mamba_ssm_dtype",
    "prefill_attention_backend", "decode_attention_backend", "sampling_backend",
    "enable_deterministic_inference", "skip_tokenizer_init", "enable_metrics",
    "disable_cuda_graph", "disable_overlap_schedule", "speculative_algorithm",
    "speculative_num_steps", "speculative_eagle_topk", "speculative_num_draft_tokens",
    "speculative_dflash_block_size", "speculative_draft_kv_cache_dtype",
    "speculative_draft_attention_backend", "speculative_draft_window_size",
    "speculative_dflash_draft_kv_ring",
    "speculative_use_block_verification", "speculative_use_rejection_sampling",
    "speculative_accept_threshold_single", "speculative_accept_threshold_acc",
)
META = ("id", "finish_reason", "prompt_tokens", "completion_tokens", "cached_tokens",
        "num_retractions", "reasoning_tokens", "e2e_latency", "first_token_latency",
        "decode_throughput", "weight_version")


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def args_for(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server", type=Path, required=True, help="JSON kwargs for sglang.Engine")
    p.add_argument("--mode", required=True, help="ar, mtp, a locked draft alias, candidate or a sweep label")
    p.add_argument("--split", choices=("validation", "test"), required=True)
    p.add_argument("--prompts", type=Path, help="Required except for a validation startup probe")
    p.add_argument("--out", type=Path, required=True, help="Results root; one subdirectory per mode")
    p.add_argument("--freeze", type=Path, help="Required for the sealed test split")
    p.add_argument("--phase", choices=(*PHASES, "all"), default="greedy")
    p.add_argument("--context-length", type=int, help="Total input + output limit, defaults to server JSON or 4096")
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--natural-eos", action="store_true",
                   help="Stop measured greedy/sample requests at the first teacher EOS or cap")
    p.add_argument("--probe-only", action="store_true",
                   help="Only check the resolved engine and batched request counters")
    p.add_argument("--prewarm-contexts", nargs="?", const="auto", metavar="auto|N,N,...|off",
                   help="Run unscored greedy prefixes of the pinned synthetic context before timing")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--sample-repeats", type=int, default=1)
    p.add_argument("--draws", type=int, default=128, help="Two-token draws per independent probe")
    p.add_argument("--ids", help="Comma-separated prompt IDs or @path with one ID per line")
    p.add_argument("--sample-ids", help="Optional subset of --ids for the sample phase")
    p.add_argument("--probe-prompts", type=Path, help="Independent distribution prompts in JSONL")
    p.add_argument("--timeout", type=int, default=180, help="Seconds per generation")
    a = p.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", a.mode):
        p.error("invalid mode label")
    if a.split == "test" and not a.freeze:
        p.error("test requires --freeze")
    if a.prompts is None and (not a.probe_only or a.split == "test"):
        p.error("--prompts is required for measurements or a sealed split")
    server_length = load(a.server).get("context_length")
    if a.context_length is None:
        a.context_length = server_length if server_length is not None else FIXED["context_length"]
    if not (1 <= a.max_new_tokens < a.context_length <= 32768) or min(
            a.repeats, a.sample_repeats, a.timeout) < 1 or a.draws < 2:
        p.error("invalid token limit, repetitions, draws or timeout")
    return a


def check_freeze(a):
    if a.split != "test":
        return None
    from freeze import verify_manifest
    lock = load(a.freeze)
    if (not re.fullmatch("[a-f0-9]{64}", lock.get("candidate_sha256", ""))
            or not re.fullmatch("[a-f0-9]{64}", lock.get("config_sha256", ""))):
        raise ValueError("sealed test requires a complete v1 freeze")
    verify_manifest(lock, a.prompts, a.ids, a.sample_ids)
    return lock


def select(rows, value):
    keys = {str(row["id"]) for row in rows}
    if len(keys) != len(rows) or not keys:
        raise ValueError("empty prompts or duplicate prompt IDs")
    if not value:
        return rows
    items = Path(value[1:]).read_text().splitlines() if value.startswith("@") else value.split(",")
    wanted = {v.strip() for v in items if v.strip()}
    if not wanted or wanted - keys:
        raise ValueError(f"unknown or empty prompt selection: {sorted(wanted - keys)}")
    return [row for row in rows if str(row["id"]) in wanted]


def check_target(path, root):
    """Hash large locked shards once per unchanged local file identity across phases."""
    cache = root / ".target-verified.json"
    previous = load(cache) if cache.exists() else {}
    stamps = {}
    for name, entry in LOCK["teacher"]["files"].items():
        if not (name.endswith(".safetensors") or name in
                ("config.json", "generation_config.json", "model.safetensors.index.json")):
            continue
        file = path / name
        stat = file.stat()
        stamp = [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, entry]
        if previous.get(name) != stamp and not valid(file, entry):
            raise ValueError(f"unverified target file {name}")
        stamps[name] = stamp
    tmp = root / f".verified-{os.getpid()}.json"
    tmp.write_text(json.dumps(stamps))
    tmp.replace(cache)


def algorithm(value):
    name = (value or "AR").upper()
    return "EAGLE" if name == "NEXTN" else name


def dflash_width(server):
    widths = [int(server[key]) for key in ("speculative_dflash_block_size", "speculative_num_draft_tokens")
              if server.get(key) is not None]
    if len(set(widths)) > 1 or (widths and widths[0] not in (4, 8)):
        raise ValueError("DFlash needs a single matching requested width of 4 or 8")
    return widths[0] if widths else 8


def locked_draft(label):
    """Match a single serving directory, including releases stored below the repo root."""
    files = LOCK[label].get("files", {})
    weights = [Path(key) for key in files if Path(key).name == "model.safetensors"]
    if len(weights) != 1 or weights[0].is_absolute() or ".." in weights[0].parts:
        raise ValueError(f"ambiguous or incomplete draft lock for {label}")
    path = weights[0]
    expected = files[str(path)].get("sha256")
    config = files.get(str(path.with_name("config.json")))
    if not expected or not config:
        raise ValueError(f"incomplete draft lock for {label}")
    return path.parent, expected, config


def configure(a, freeze):
    server = load(a.server)
    for key, value in dict(FIXED, context_length=a.context_length).items():
        if server.setdefault(key, value) != value:
            raise ValueError(f"{key} must be {value}")
    if float(os.environ.get("SGLANG_SIMULATE_ACC_LEN", "-1")) > 0:
        raise ValueError("simulated acceptance is forbidden")
    kind = algorithm(server.get("speculative_algorithm"))
    label = a.mode.lower()
    locked = label in LOCK and label != "teacher"
    if locked or label in ("ar", "mtp", "candidate"):
        expected = {"ar": "AR", "mtp": "EAGLE"}.get(label, "DFLASH")
        if kind != expected:
            raise ValueError("mode disagrees with requested speculative algorithm")
    draft = server.get("speculative_draft_model_path")
    if locked:
        subdir, expected_hash, config_entry = locked_draft(label)
        if draft and subdir != Path(".") and not (Path(draft)/"model.safetensors").is_file():
            draft = server["speculative_draft_model_path"] = str(Path(draft)/subdir)
    digest = config_hash = None
    if draft and not (kind == "EAGLE" and Path(draft).resolve() == Path(server["model_path"]).resolve()):
        draft = Path(draft)
        digest = sha(draft / "model.safetensors")
        config_hash = sha(draft / "config.json")
    if kind == "DFLASH":
        if not digest:
            raise ValueError("DFLASH requires a local draft path")
        server["speculative_dflash_block_size"] = dflash_width(server)
        if label in DMTP_MODES and dflash_width(server) != 8:
            raise ValueError("the locked DMTP dual-anchor layout requires width 8")
        server.setdefault("speculative_draft_kv_cache_dtype", "bf16")
    if kind in ("DFLASH", "EAGLE"):
        server.setdefault("speculative_use_block_verification", True)
    if locked:
        if digest != expected_hash:
            raise ValueError(f"wrong weights for {a.mode}")
        if not valid(draft/"config.json", config_entry):
            raise ValueError(f"wrong serving config for {a.mode}")
        if label in DMTP_MODES:
            server.setdefault("speculative_draft_attention_backend", "flashinfer")
            if server.get("speculative_draft_window_size") is not None:
                raise ValueError("DMTP needs shared draft KV and its original full-attention layer")
    elif kind == "DFLASH" and label == "teacher":
        raise ValueError("teacher is not a draft alias")
    elif freeze and kind == "DFLASH":
        if digest != freeze["candidate_sha256"] or (
                "config_sha256" in freeze and config_hash != freeze["config_sha256"]):
            raise ValueError("draft does not match the frozen candidate")
    if kind == "AR" and draft:
        raise ValueError("AR must not load a draft")
    return server, kind, digest, config_hash


def inspect_engine(engine, server, kind):
    info = engine.get_server_info()
    expected = dict(FIXED, context_length=server.get("context_length", FIXED["context_length"]))
    if any(info.get(k) != v for k, v in expected.items()):
        raise RuntimeError(f"resolved settings changed: { {k: info.get(k) for k in FIXED} }")
    if algorithm(info.get("speculative_algorithm")) != kind:
        raise RuntimeError("speculative algorithm was changed or silently disabled")
    if "json_model_override_args" in server and (
            json.loads(info.get("json_model_override_args") or "{}") != json.loads(server["json_model_override_args"])):
        raise RuntimeError("model overrides changed")
    for field in ("moe_runner_backend", "chunked_prefill_size", "qsa_indexer_dtype",
                  "enable_deterministic_inference", "disable_overlap_schedule"):
        if field in server and info.get(field) != server[field]:
            raise RuntimeError(f"resolved {field} differs from request: {info.get(field)!r}")
    for k in ("model_path", "speculative_draft_model_path"):
        if server.get(k) and Path(server[k]).resolve() != Path(info.get(k) or "").resolve():
            raise RuntimeError(f"loaded {k} disagrees with the requested path")
    width = int(info.get("speculative_num_draft_tokens") or 0) if kind != "AR" else 0
    if kind != "AR" and width < 2:
        raise RuntimeError("speculative mode has no proposal slots")
    if kind == "DFLASH":
        if width != dflash_width(server) or info.get("speculative_dflash_block_size") not in (None, width):
            raise RuntimeError("DFlash verification width differs from server request")
        if info.get("speculative_draft_kv_cache_dtype") not in ("bf16", "bfloat16"):
            raise RuntimeError("expected a BF16 draft cache")
    if kind == "EAGLE" and server.get("speculative_num_draft_tokens") not in (None, width):
        raise RuntimeError("MTP verification width differs from server request")
    if (server.get("speculative_draft_attention_backend") and
            server["speculative_draft_attention_backend"] != info.get("speculative_draft_attention_backend")):
        raise RuntimeError("draft attention backend was silently changed")
    if kind in ("DFLASH", "EAGLE") and not info.get("speculative_use_block_verification"):
        raise RuntimeError("block verification is not active")
    if kind == "EAGLE" and not info.get("speculative_use_rejection_sampling"):
        raise RuntimeError("MTP block verification requires sampled proposals")
    for key in ("speculative_accept_threshold_single", "speculative_accept_threshold_acc"):
        if info.get(key, 1.0) != 1.0:
            raise RuntimeError("relaxed speculative verification threshold")
    return {k: info.get(k) for k in FIELDS}, width


def input_count(row):
    count = len(row["input_ids"]) if "input_ids" in row else row["input_tokens"]
    if type(count) is not int or count <= 0 or row.get("input_tokens", count) != count:
        raise ValueError("invalid input token count")
    return count


def check_counts(row, width):
    """Mirror SGLang's visible output AL and audit raw, pre-truncation draft counters."""
    meta, emitted = row["meta"], row["output_ids"]
    n, limit = len(emitted), row["params"]["max_new_tokens"]
    finish = meta.get("finish_reason") or {}
    natural = not row["params"]["ignore_eos"]
    if finish.get("type") == "stop":
        valid_finish = (natural and n > 0 and finish.get("matched") == emitted[-1]
                        and emitted[-1] in EOS and EOS.isdisjoint(emitted[:-1]))
    else:
        valid_finish = (finish.get("type") == "length" and n == limit
                        and finish.get("length", limit) == limit
                        and (not natural or EOS.isdisjoint(emitted)))
    if (not 1 <= n <= limit or not valid_finish or meta["completion_tokens"] != n
            or meta["prompt_tokens"] != input_count(row) or meta.get("num_retractions", 0)
            or meta.get("cached_tokens", 0)):
        raise ValueError("length, finish, prompt, prefix cache or retraction mismatch")
    if not all(type(t) is int and 0 <= t < 248320 for t in emitted):
        raise ValueError("invalid output token")
    checks = meta.get("spec_verify_ct", 0)
    if not width or n == 1:
        if checks or any(meta.get(k, 0) for k in COUNTERS):
            raise ValueError("unexpected speculation on AR or a prefill-only call")
        return {"verify": 0, "al": None, "truncated_tail": 0}
    if type(checks) is not int or not 1 <= checks <= n - 1:
        raise ValueError("missing or invalid verification count")
    missing = sorted(set(COUNTERS) - meta.keys())
    if missing:
        raise ValueError(f"missing request-level speculative counters: {missing}")
    good, proposals = meta["spec_num_correct_drafts"], meta["spec_num_proposed_drafts"]
    hist = meta["spec_correct_drafts_histogram"]
    if (not hist or len(hist) > width or any(type(x) is not int or x < 0 for x in hist)
            or sum(hist) != checks or sum(k*v for k, v in enumerate(hist)) != good
            or proposals != checks * (width - 1)
            or not math.isclose(meta["spec_accept_length"], n/checks, rel_tol=1e-6)
            or not math.isclose(meta["spec_accept_rate"], good/proposals, rel_tol=1e-6)):
        raise ValueError("inconsistent speculative counts, rates or histogram")
    # SGLang counts full accepted runs before output_ids_through_stop slices the last one.
    tail = 1 + checks + good - n
    if not 0 <= tail < width or not any(hist[tail:]):
        raise ValueError("impossible final speculative run truncation")
    return dict(verify=checks, al=n/checks, truncated_tail=tail,
                decode_only_tokens_per_verify=(n-1)/checks)


def params(phase, n, natural=False):
    greedy = phase == "greedy"
    return dict(max_new_tokens=n, ignore_eos=not natural, no_stop_trim=True,
                temperature=0.0 if greedy else 1.0,
                top_p=1.0 if greedy else 0.95, top_k=1 if greedy else 20, min_p=0.0,
                frequency_penalty=0.0, presence_penalty=0.0, repetition_penalty=1.0)


def prewarm_plan(a, tok):
    """Use only synthetic, committed token prefixes, independent of split, mode and phase."""
    if a.prewarm_contexts in (None, "off"):
        return None
    if sha(PREWARM_SOURCE) != PREWARM_SHA:
        raise ValueError("synthetic prewarm source changed")
    row = load(PREWARM_SOURCE)
    ids = prompt_ids(tok, row["prompt"])
    if len(ids) != row["prompt_tokens"] or token_hash(ids) != row["prompt_sha256"]:
        raise ValueError("synthetic prewarm tokenization changed")
    limit = min(len(ids), a.context_length - PREWARM_LIMIT)
    if a.prewarm_contexts == "auto":
        # Leave headroom for the last speculative window in a smaller server context.
        cap = min(limit, a.context_length - 32)
        lengths = list(dict.fromkeys(min(n, cap) for n in PREWARM_LENGTHS))
    else:
        lengths = [int(n) for n in a.prewarm_contexts.split(",")]
    if not lengths or len(set(lengths)) != len(lengths) or not 1 <= min(lengths) <= max(lengths) <= limit:
        raise ValueError("prewarm contexts must be distinct positive lengths within source and context limits")
    settings = params("greedy", PREWARM_LIMIT)
    summary = dict(source_sha256=PREWARM_SHA, seed=FIXED["random_seed"], params=settings,
                   input_tokens=lengths, prompt_sha256=[token_hash(ids[:n]) for n in lengths])
    return ids, summary


def prewarm(engine, plan, width, timeout, folder):
    """Run once per engine process. Keep diagnostics outside all phase ledgers."""
    ids, summary = plan
    session = uuid.uuid4().hex
    path = folder/f"prewarm-{session}.json"
    evidence = dict(plan=summary, completed=False, requests=[])
    atomic_json(path, evidence)
    for i, n in enumerate(summary["input_tokens"]):
        job = dict(seq=i, role="prewarm_context", input_ids=ids[:n], input_tokens=n,
                   prompt_sha256=summary["prompt_sha256"][i], params=summary["params"])
        record = generate(engine, job, timeout, session)
        del record["input_ids"]
        evidence["requests"].append(record)
        try:
            record["audit"] = check_counts(record, width)
        finally:
            atomic_json(path, evidence)
        print(f"prewarm {n}: {record['elapsed_ns']/1e9:.3f}s", flush=True)
    evidence["completed"] = True
    atomic_json(path, evidence)
    return summary


def plan(a, phase, tok):
    if phase == "distribution":
        rows = select(list(read_rows(a.probe_prompts)) if a.probe_prompts else PROBES, None)
    else:
        rows = select(list(read_rows(a.prompts)), a.ids)
        if phase == "sample":
            rows = select(rows, a.sample_ids)
    prepared = [(row, prompt_ids(tok, row["prompt"])) for row in rows]
    warm = (dict(id="warmup", lang="zh", scenario="warmup"), prompt_ids(tok, WARMUP))
    schedule = []

    def add(tag, item, trial, length):
        row, ids = item
        if not ids or len(ids) + length > a.context_length:
            raise ValueError(f"prompt {row['id']} does not fit fixed context")
        fingerprint = token_hash(ids)
        if row.get("prompt_sha256", fingerprint) != fingerprint or row.get("prompt_tokens", len(ids)) != len(ids):
            raise ValueError(f"tokenized prompt changed: {row['id']}")
        natural = a.natural_eos and phase != "distribution" and tag == "measure"
        benchmark = row.get("benchmark")
        suite = row.get("suite") or ("public" if benchmark else "private")
        if phase == "distribution" or tag != "measure":
            suite = row.get("suite") or "probe"
        schedule.append(dict(seq=len(schedule), role=tag, id=str(row["id"]), lang=row["lang"],
                             scenario=row["scenario"], trial=trial, input_ids=ids, input_tokens=len(ids),
                             benchmark=benchmark, suite=suite, prompt_sha256=fingerprint,
                             params=params(phase, length, natural)))

    limit = 2 if phase == "distribution" else a.max_new_tokens
    repeats = {"greedy": a.repeats, "sample": a.sample_repeats, "distribution": a.draws}[phase]
    for trial in range(repeats):
        if phase != "distribution" or trial == 0:
            add("warmup", warm, trial, limit)
        if trial == 0:
            for n in (1, 2, 9):
                add("boundary", warm, trial, n)
        order = list(prepared)
        random.Random(FIXED["random_seed"] + trial).shuffle(order)
        for item in order:
            add("measure", item, trial, limit)
    return schedule


@contextlib.contextmanager
def deadline(seconds):
    def expired(signum, frame):
        raise TimeoutError(f"SGLang request exceeded {seconds}s")
    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def generate(engine, job, timeout, session):
    with deadline(timeout):
        start = time.perf_counter_ns()
        result = engine.generate(input_ids=list(job["input_ids"]), sampling_params=dict(job["params"]))
        duration = time.perf_counter_ns() - start
    meta = {k: v for k, v in result["meta_info"].items() if k in META or k.startswith("spec_")}
    return dict(**job, session=session, elapsed_ns=duration, meta=meta,
                output_ids=list(result["output_ids"]))


def counter_probe(engine, tok, width, timeout, evidence=None):
    """Queue two different limits through the batch API, with server concurrency still one."""
    inputs = [prompt_ids(tok, WARMUP), prompt_ids(tok, "请简述地球自转。")]
    settings = [params("greedy", n) for n in (1, 9)]
    with deadline(timeout):
        replies = engine.generate(input_ids=[list(x) for x in inputs],
                                  sampling_params=[dict(p) for p in settings])
    if not isinstance(replies, (list, tuple)) or len(replies) != 2:
        raise ValueError("expected two individual results from the SGLang batch API")
    records = []
    for ids, sampling, reply in zip(inputs, settings, replies):
        meta = {k: v for k,v in reply["meta_info"].items() if k in META or k.startswith("spec_")}
        row = dict(input_tokens=len(ids), prompt_sha256=token_hash(ids), params=sampling,
                   meta=meta, output_ids=list(reply["output_ids"]))
        records.append(row)
    if evidence is not None:
        evidence["requests"] = records
    for row in records:
        row["audit"] = check_counts(row, width)
    if not all(r["meta"].get("id") for r in records) or len({r["meta"]["id"] for r in records}) != 2:
        raise ValueError("batch probe did not return two distinct request IDs")
    return records


def check_dmtp_worker(witness):
    expected = dict(worker="DMTPWorkerV2", mtp="Qwen4ExpForCausalLMMTP", block_size=8,
                    aux_width=10240, hc_width=8192, selector_top_k=16, native_prefill_and_verify=True)
    if witness != expected:
        raise RuntimeError("missing or incorrect native DMTP prefill/verify witness")
    return expected


def run_phase(a, phase, engine, tok, identity, witness_path=None):
    folder = a.out / a.mode / phase
    folder.mkdir(parents=True, exist_ok=True)
    schedule = plan(a, phase, tok)
    width = identity["width"]
    paired = (identity["prewarm"], schedule) if "prewarm" in identity else schedule
    manifest = dict(**identity, phase=phase, requests=len(schedule),
                    stopping="natural_eos_or_cap" if a.natural_eos and phase != "distribution" else "fixed_length",
                    schedule_sha256=hashlib.sha256(json.dumps(paired, sort_keys=True).encode()).hexdigest())
    if (folder/"manifest.json").exists():
        if load(folder/"manifest.json") != manifest:
            raise ValueError(f"cannot mix changed inputs, runtime or request settings in {folder}")
    else:
        atomic_json(folder/"manifest.json", manifest)
    raw = folder/"records"
    raw.mkdir(exist_ok=True)
    session = uuid.uuid4().hex
    paths = [raw / f"{i:06d}.json" for i in range(len(schedule))]
    missing = [i for i, path in enumerate(paths) if not path.exists()]
    # The sample and distribution phases share a seeded engine in an all-phase
    # invocation. Revisit the entire sampling prefix when resuming the latter.
    replay_prefix = (phase == "sample" and a.phase == "all" and
                     not (folder.parent/"distribution"/"complete.json").exists())
    rows = []
    replayed = 0
    if (a.mode.lower() in DMTP_MODES and not missing and not (folder/"complete.json").exists()
            and witness_path and not witness_path.is_file()):
        # A crash can occur between the last durable record and the completion marker.
        # Establish the new worker's identity without replacing any timed request.
        proof = generate(engine, schedule[0], a.timeout, session)
        proof["audit"] = check_counts(proof, width)
        atomic_json(folder/f"recovery-warmup-{session}.json", proof)
    for job, file in zip(schedule, paths):
        if file.exists():
            row = load(file)
            if any(row.get(k) != v for k, v in job.items()) or row["audit"] != check_counts(row, width):
                raise ValueError(f"corrupt saved record: {file}")
            if replay_prefix or (missing and (phase != "greedy" or job["role"] == "warmup")):
                # Restarting a seeded process also restarts its stochastic stream.
                # Advance it through completed random requests; never count them twice.
                check_counts(generate(engine, job, a.timeout, session), width)
                replayed += 1
        else:
            row = generate(engine, job, a.timeout, session)
            try:
                row["audit"] = check_counts(row, width)
            except Exception:
                atomic_json(folder / f"failed-{job['seq']}-{session}.json", row)
                raise
            atomic_json(file, row)
            if job["seq"] % 20 == 0:
                print(f"{a.mode} {phase}: {job['seq']+1}/{len(schedule)}", flush=True)
        rows.append(row)
    tmp = folder/".raw.jsonl.tmp"
    with tmp.open("w", encoding="utf-8") as writer:
        for r in rows:
            print(json.dumps(r, ensure_ascii=False, allow_nan=False), file=writer)
    tmp.replace(folder/"raw.jsonl")
    info = dict(records=len(rows), measured=sum(r["role"] == "measure" for r in rows),
                raw_sha256=sha(folder/"raw.jsonl"), manifest_sha256=sha(folder/"manifest.json"))
    if a.mode.lower() in DMTP_MODES:
        if witness_path and witness_path.is_file():
            witness = load(witness_path)
        elif not missing and (folder/"complete.json").is_file():
            witness = load(folder/"complete.json").get("dmtp_worker")
        else:
            witness = None
        info["dmtp_worker"] = check_dmtp_worker(witness)
    atomic_json(folder/"complete.json", info)
    print(json.dumps(dict(mode=a.mode, phase=phase, rng_replays=replayed, **info)), flush=True)


def engine_sources(sglang, require_dmtp=False, require_qsa=False):
    from patch_marlin import AFTER, RELATIVE, stamp
    base = Path(sglang.__file__).resolve().parent / "srt"
    files = {"models/qwen4_exp.py", "speculative/dflash_worker_v2.py",
             "speculative/eagle_worker_v2.py", "speculative/spec_decoding_metrics.py"}
    # Preserve the original source ledger for older runs on the pinned engine.
    if (base/RELATIVE).is_file() and stamp(base/RELATIVE) == AFTER:
        files.add(RELATIVE)
    if require_dmtp or (base/"speculative/dmtp_worker.py").is_file():
        from patch_dmtp import manifest
        for path, item in manifest()["files"].items():
            relative = path.removeprefix("python/sglang/srt/")
            if not (base/relative).is_file() or sha(base/relative) != item["after"]:
                raise ValueError(f"DMTP engine source mismatch at {relative}")
            files.add(relative)
    if require_qsa or (base/"mem_cache/qsa_kv_pool.py").is_file():
        from patch_qsa import manifest as qsa_manifest
        state = None
        for path, item in qsa_manifest()["files"].items():
            relative = path.removeprefix("python/sglang/srt/")
            digest = sha(base/relative) if (base/relative).is_file() else None
            current = next((s for s in ("after", "before") if digest == item[s]), None)
            if current is None or (state and current != state) or (require_qsa and current != "after"):
                raise ValueError(f"QSA engine source mismatch at {relative}")
            state = current
            files.add(relative)
    return {f: sha(base/f) for f in sorted(files) if (base/f).exists()}


def hardware(engine_source):
    import torch
    props = torch.cuda.get_device_properties(0)
    ident = hashlib.sha256(str(props.uuid).encode()).hexdigest() if getattr(props, "uuid", None) else None
    return dict(gpu=props.name, gpu_uuid_hash=ident, memory_bytes=props.total_memory,
                compute=[props.major, props.minor], torch=str(torch.__version__),
                cuda=torch.version.cuda, engine_source=engine_source)


def run(a):
    freeze = check_freeze(a)
    server, kind, digest, config_hash = configure(a, freeze)
    folder = a.out/a.mode
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/".running").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        target = Path(server["model_path"])
        check_target(target, a.out)
        tok = tokenizer(target)
        warm = prewarm_plan(a, tok)
        import sglang
        dmtp = a.mode.lower() in DMTP_MODES
        sources = engine_sources(sglang, require_dmtp=dmtp, require_qsa=(
            a.split == "test" or (kind == "DFLASH" and dflash_width(server) == 8)))
        witness = None
        if dmtp:
            witness = (folder/f"native-{uuid.uuid4().hex}.json").resolve()
            os.environ["Q4_CJK_DMTP_WITNESS"] = str(witness)
        engine = sglang.Engine(**server)
        try:
            resolved, width = inspect_engine(engine, server, kind)
            probe = dict(resolved=resolved, width=width, mode=a.mode, engine_source=sources)
            try:
                counter_probe(engine, tok, width, a.timeout, probe)
                if dmtp:
                    probe["dmtp_worker"] = check_dmtp_worker(load(witness) if witness.is_file() else None)
            except Exception as exc:
                probe["error"] = str(exc)
                atomic_json(folder/f"failed-counters-{uuid.uuid4().hex}.json", probe)
                raise
            atomic_json(folder/f"counters-{uuid.uuid4().hex}.json", probe)
            if warm:
                prewarm(engine, warm, width, a.timeout, folder)
            if a.probe_only:
                print(json.dumps(probe, ensure_ascii=False))
                return
            identity = dict(mode=a.mode, split=a.split, prompts_sha256=sha(a.prompts),
                            freeze=freeze, target=LOCK["teacher"]["revision"],
                            draft_sha256=digest, draft_config_sha256=config_hash,
                            algorithm=kind, width=width, resolved=resolved, hardware=hardware(sources),
                            server_json_sha256=sha(a.server),
                            seed_policy="engine random_seed=42; fixed prompt order; no per-request seed")
            if warm:
                identity["prewarm"] = warm[1]
            for phase in (PHASES if a.phase == "all" else (a.phase,)):
                run_phase(a, phase, engine, tok, identity, witness)
        finally:
            engine.shutdown()


def main():
    run(args_for())


if __name__ == "__main__":
    main()
