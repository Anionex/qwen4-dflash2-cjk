"""Run the independent public-benchmark supplement on Mac after candidate freeze."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from common import atomic_json, read_rows
from mac_bench import sample, sha
from mac_report import report

SALT = "q4-mac-public-v1/"
PUBLIC_SHA256 = "3359be5025f75b1350e311cb39bd0151b44f2782f50944609ea5a7b263951d1c"


def key(value):
    return hashlib.sha256((SALT + value).encode("utf8")).digest()


def round_robin(buckets):
    ordered = [buckets[k] for k in sorted(buckets, key=key)]
    return [bucket[i] for i in range(max(map(len, ordered))) for bucket in ordered if i < len(bucket)]


def choose(rows, per_lang):
    """Represent benchmarks first, then cycle scenarios within each benchmark."""
    sample(rows, 0)  # Check IDs and required fields independently of the main sample order.
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in rows:
        if not isinstance(r.get("benchmark"), str) or not r["benchmark"].strip():
            raise ValueError("benchmark name required")
        groups[r["lang"]][r["benchmark"]][r["scenario"]].append(r)
    if set(groups) != {"zh", "ja", "ko", "en", "code"} or per_lang not in (3, 4):
        raise ValueError("expected zh, ja, ko, en, code with 3 or 4 items each")
    selected = []
    for lang, benchmarks in groups.items():
        draws = {}
        for name, scenarios in benchmarks.items():
            draws[name] = round_robin({k: sorted(v, key=lambda r: key(r["id"])) for k, v in scenarios.items()})
        ranked = round_robin(draws)
        if len(ranked) < per_lang:
            raise ValueError(f"insufficient {lang} public prompts")
        selected.extend(ranked[:per_lang])
    return sorted(selected, key=lambda r: key(r["id"]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--sha256", help="optional additional check against the sealed source digest")
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--tc", type=Path, help="pinned TC-v1 draft")
    p.add_argument("--onpolicy", type=Path, help="pinned OnPolicy Distill draft")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--per-lang", type=int, choices=[3, 4], default=4)
    p.add_argument("--runner", type=Path, help="local wrapper with model, recipe and worker paths already bound")
    binding = ("recipe", "weights", "teacher", "original", "incoai", "worker-python")
    for k in binding:
        p.add_argument("--" + k, type=Path)
    a = p.parse_args()
    if bool(a.tc) != bool(a.onpolicy):
        p.error("the extended public comparison requires both --tc and --onpolicy")
    extra = ["--tc", a.tc, "--onpolicy", a.onpolicy] if a.tc else []
    modes = ["ar", "mtp", "original", "incoai"] + (["tc", "onpolicy"] if extra else []) + ["cjk"]
    if a.runner:
        if any(getattr(a, k.replace("-", "_")) for k in binding):
            p.error("use either --runner or explicit engine paths")
        runner = [a.runner.resolve()]
    else:
        runner = [sys.executable, "-B", Path(__file__).with_name("mac_bench.py")]
        for k in binding:
            path = getattr(a, k.replace("-", "_"))
            if not path:
                p.error(f"provide --{k} or --runner")
            runner.extend(["--" + k, path])
    import freeze
    seal = freeze.read_seal(a.candidate)
    expected = seal["sources"]["public"]["sha256"]
    if seal.get("panel") == "independent" and a.per_lang != 4:
        p.error("the independent supplement uses four prompts per language")
    if a.sha256 is None:
        a.sha256 = expected
    if a.sha256 != expected or sha(a.input) != expected:
        p.error("public input must match the preregistered digest")
    chosen = choose(list(read_rows(a.input)), a.per_lang)
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    data = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in chosen).encode()
    selection = out/"selection.json"
    receipt = dict(supplement=True, source_sha256=a.sha256, per_lang=a.per_lang, salt=SALT, modes=modes,
                   selected_sha256=hashlib.sha256(data).hexdigest(),
                   items=[{k: r[k] for k in ("id", "lang", "benchmark", "scenario")} for r in chosen],
                   script_sha256=sha(Path(__file__)))
    if selection.exists() and json.loads(selection.read_text()) != receipt:
        p.error("selection changed, use a new output directory")
    atomic_json(selection, receipt)
    path = out/"selected.jsonl"
    path.write_bytes(data)
    subprocess.run([*runner, "--input", path, "--candidate", a.candidate, *extra, "--out", out,
                    "--context", "4096", "--expert-memory", "6G", "--tokens", "128", "--repeats", "3"], check=True)
    plan = json.loads((out/"plan.json").read_text())
    if plan["kernel"]["profile"] != "linear" or plan["modes"] != modes:
        raise ValueError("unexpected kernel profile or mode order")
    rows = list(read_rows(out/"raw.jsonl"))
    cells = Counter((r["id"], r["mode"], r["trial"]) for r in rows)
    wanted = Counter((r["id"], mode, trial) for r in chosen
                     for mode in modes for trial in (1, 2, 3))
    if cells != wanted:
        raise ValueError("incomplete public supplement")
    names = {r["id"]: r["benchmark"] for r in chosen}
    grouped = report([dict(r, scenario=names[r["id"]]) for r in rows])["groups"]
    by_benchmark = {b: grouped["scenario/"+b] for b in sorted(set(names.values()))}
    atomic_json(out/"by-benchmark.json", by_benchmark)
    # Keep local prompt text and token streams out of distributable benchmark evidence.
    release = out/"release"
    release.mkdir(exist_ok=True)
    atomic_json(release/"selection.json", receipt)
    atomic_json(release/"plan.json", plan)
    atomic_json(release/"by-benchmark.json", by_benchmark)
    summary = report(rows)
    for d in summary["greedy_differences_vs_ar"]:
        del d["ar_id"], d["mode_id"]
    atomic_json(release/"summary.json", summary)
    with (release/"raw.jsonl").open("w", encoding="utf8") as log:
        for row in rows:
            item = {k: v for k, v in row.items() if k not in ("output_ids", "input_ids", "prompt", "greedy_audit")}
            item.update(benchmark=names[row["id"]], prompt_tokens=row["prompt"])
            log.write(json.dumps(item, ensure_ascii=False, allow_nan=False)+"\n")
    print(f"public supplement complete, {len(rows)} calls across {len(chosen)} prompts", flush=True)


if __name__ == "__main__":
    main()
