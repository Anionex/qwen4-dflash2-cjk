"""Export or verify completed CPU-readable SGLang ledgers. No inference is run.

    python scripts/export_engine_study.py --root work/engine-test --out work/engine-public
    python scripts/export_engine_study.py --layout bench --root work/test --out work/test-public
    python scripts/export_engine_study.py --verify work/engine-public

The engine layout uses all four greedy cells. The bench layout defaults to the
eleven V1 modes and all phases. Use --modes and --phase for another bench run.
An existing report, when present, must reproduce before export. --audit-only
prints the echo commitments and affected sources without exporting anything.

For suite=public, output_ids are random comparison symbols scoped to one
question across the whole export, including repeats, phases and engines.
The two reserved stop labels are exchanged to preserve the stock EOS checks.
output_sha256 hashes the complete original sequence as little-endian int64s.
First-occurrence numbering across requests gives the same pattern digest on
both sides of the transformation. The mapping exists only in process memory.
Equality patterns, lengths and original hashes can disclose repetition and
permit checking guesses. Attribution is documented in data/benchmark-notices.md.
"""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
from itertools import chain
import json
from pathlib import Path
import re
import secrets
import shutil
import tempfile

import bench
import bench_report as report
from common import ROOT, atomic_json, read_rows, token_hash
import cover_qsa
import dynamic_audit
import echo_audit
import engine_factorial as factorial
from engine_factorial import require, hashed


SCHEMA = "qwen4-comparison-symbols/v1"
MODES = ("ar", "mtp", "original", "incoai", "candidate", "tc", "onpolicy",
         "be", "dmtp", "heretic", "dmtpft")
PUBLIC_FIELDS = {"seq", "role", "id", "lang", "scenario", "trial", "input_tokens",
                 "benchmark", "suite", "prompt_sha256", "params", "session", "elapsed_ns",
                 "meta", "output_ids", "audit"}
STOP_MAP = dict(zip(sorted(bench.EOS), reversed(sorted(bench.EOS)), strict=True))


def source(row, encode_long):
    flagged = row["suite"] == "public"
    require(flagged == (row["benchmark"] is not None) and
            (not flagged or row["role"] == "measure" and row["benchmark"] in echo_audit.BENCHMARKS),
            "public benchmark and suite disagree")
    if encode_long and row["suite"] == "long":
        return "long"
    return row["benchmark"]


def plan(layout="engine", phases=None, modes=None, baseline="ar", candidate="candidate", iterations=2000,
         encode_long=False):
    require(type(iterations) is int and iterations > 0, "invalid bootstrap size")
    if layout == "engine":
        require(not modes and not phases, "engine studies use the four registered greedy cells")
        return dict(layout=layout, iterations=iterations, encode_long=encode_long)
    modes, phases = list(modes or MODES), list(phases or bench.PHASES)
    require(layout == "bench" and len(set(modes)) == len(modes) and baseline != candidate
            and baseline in modes and candidate in modes and all(
                re.fullmatch("[A-Za-z0-9][A-Za-z0-9._-]*", m) for m in modes)
            and len(set(phases)) == len(phases) and set(phases) <= set(bench.PHASES),
            "invalid benchmark modes or phases")
    return dict(layout=layout, phases=phases, modes=modes, baseline=baseline,
                candidate=candidate, iterations=iterations, encode_long=encode_long)


def groups(spec):
    if spec["layout"] == "engine":
        return {arm: [f"{arm}/{mode}/greedy" for mode in factorial.DRAFTS]
                for arm in factorial.ENGINES}
    return {".": [f"{mode}/{phase}" for phase in spec["phases"] for mode in spec["modes"]]}


def entries(spec):
    return [label for labels in groups(spec).values() for label in labels]


def inventory(root):
    result = {}
    for path in sorted(root.rglob("*")):
        require(not path.is_symlink(), "symlink in release")
        if path.is_file() and path != root/"encoding.json":
            result[str(path.relative_to(root))] = bench.sha(path)
    return result


class Symbols:
    """Only observed labels are allocated. Each question has its own injection."""
    def __init__(self):
        self.alphabets = defaultdict(set)
        self.maps = defaultdict(dict)
        self.used = defaultdict(set)

    def collect(self, row):
        self.alphabets[row["id"]].update(row["output_ids"])

    def symbol(self, question, token):
        if token in STOP_MAP:
            return STOP_MAP[token]
        mapping = self.maps[question]
        if token not in mapping:
            used, original = self.used[question], self.alphabets[question]
            require(len(used) + len(original) + len(STOP_MAP) < 248320, "symbol space exhausted")
            choice = secrets.randbelow(248320)
            while choice in used or choice in original or choice in STOP_MAP:
                choice = secrets.randbelow(248320)
            mapping[token] = choice
            used.add(choice)
        return mapping[token]

    def encode(self, row):
        ids = row["output_ids"]
        row["output_sha256"] = token_hash(ids)
        row["output_encoding"] = SCHEMA
        row["output_ids"] = [self.symbol(row["id"], t) for t in ids]
        finish = row["meta"]["finish_reason"]
        for field in ("matched", "ignored_stop"):
            if type(finish.get(field)) is int:
                finish[field] = self.symbol(row["id"], finish[field])


def profile(root, spec, *, original=False, symbols=None):
    """Hash normalized equality classes and all paired fields across the entire study."""
    classes, identities, result = defaultdict(dict), {}, {}
    original_to_pattern, pattern_to_original = {}, {}
    for label in entries(spec):
        folder = root/label
        manifest, _ = report.completed(folder)
        end = bench.load(folder/"complete.json")
        require(("redaction" in end) != original, "expected the private ledger or its encoded export")
        require((manifest["mode"], manifest["phase"]) == tuple(label.split("/")[-2:]),
                "ledger identity differs from directory")
        counts, signature = Counter(), hashlib.sha256()
        for row in read_rows(folder/"raw.jsonl"):
            if original:
                row["input_tokens"] = bench.input_count(row)
                del row["input_ids"]
            coded = source(row, spec["encode_long"])
            expected = PUBLIC_FIELDS | ({"output_encoding", "output_sha256"} if coded and not original else set())
            require(set(row) == expected and set(row["meta"]) <= set(bench.META + bench.COUNTERS)
                    | {"spec_cap_length", "spec_cap_lens_histogram"} and
                    set(row["meta"]["finish_reason"]) <= {"type", "length", "matched", "ignored_stop"},
                    "unexpected or missing ledger field")
            if row["role"] == "measure":
                identity = row["prompt_sha256"], row["suite"], row["benchmark"]
                require(identities.setdefault(row["id"], identity) == identity,
                        "question ID, fingerprint or benchmark changed between runs")
            if coded:
                if symbols is not None:
                    symbols.collect(row)
                counts[coded] += 1
                question = row["id"]
                actual = row.pop("output_ids")
                if original:
                    row["output_sha256"] = token_hash(actual)
                else:
                    require(row.pop("output_encoding") == SCHEMA and hashed(row["output_sha256"]),
                            "missing original output digest or symbol encoding")
                ordinal = classes[question]
                pattern = tuple(ordinal.setdefault(t, len(ordinal)) for t in actual)
                key = (question, row["output_sha256"])
                require(original_to_pattern.setdefault(key, pattern) == pattern and
                        pattern_to_original.setdefault((question, pattern), key) == key,
                        "equality classes and whole-sequence digests disagree")
                row["output_classes"] = pattern
                finish = row["meta"]["finish_reason"]
                for field in ("matched", "ignored_stop"):
                    if type(finish.get(field)) is int:
                        require(finish[field] in ordinal, "unrecognized stop label")
                        finish[field] = ordinal[finish[field]]
            signature.update(json.dumps(row, sort_keys=True, allow_nan=False).encode() + b"\n")
        redaction = end.get("redaction", {})
        raw_hash = end["raw_sha256"] if original else redaction["source_raw_sha256"]
        end_hash = bench.sha(folder/"complete.json") if original else redaction["source_complete_sha256"]
        require(hashed(raw_hash) and hashed(end_hash), "missing source checksums")
        result[label] = dict(source_raw_sha256=raw_hash, source_complete_sha256=end_hash,
                             manifest_sha256=end["manifest_sha256"], normalized_sha256=signature.hexdigest(),
                             public_requests=dict(sorted(counts.items())))
    return result


def echoes(root, spec):
    result = {}
    for group, labels in groups(spec).items():
        paths = sorted(root/k/"raw.jsonl" for k in labels)
        rows = (row for path in paths for row in read_rows(path) if source(row, spec["encode_long"]))
        first = next(rows, None)
        if first is None:
            continue
        data = echo_audit.audit(chain([first], rows), min_span=16, public_only=not spec["encode_long"])
        existing = root/group/"echo.json"
        if existing.is_file() and not spec["encode_long"]:
            require(bench.load(existing) == data, f"stale echo audit for {group}")
        result[group] = data
    return result


def receipts(root, spec, profiles):
    result = {}
    for arm, labels in groups(spec).items():
        counts = Counter()
        for label in labels:
            counts.update(profiles[label]["public_requests"])
        if not counts:
            continue
        path = root/arm/"echo.json"
        data = bench.load(path)
        require(data["min_span"] == 16 and data["public_only"] == (not spec["encode_long"])
                and {k: v["requests"] for k, v in data["by_source"].items()} == counts
                and sum(counts.values()) == data["total"]["requests"]
                and data["questions"] == len(data["by_id"])
                and sum(v["long_echo_questions"] for v in data["by_source"].values()) ==
                data["long_echo_questions"], "incomplete benchmark or echo coverage")
        result[arm] = dict(echo_sha256=bench.sha(path),
                           cells={k: profiles[k]["source_raw_sha256"] for k in labels},
                           recoded_sources=sorted(counts),
                           echo_sources=sorted(k for k, v in data["by_source"].items()
                                               if v["long_echo_questions"]))
    return result


def recode(folder, symbols, encode_long):
    path = folder/"raw.jsonl"
    end = bench.load(folder/"complete.json")
    count = 0
    temp = folder/"encoded.tmp"
    with temp.open("x", encoding="utf-8") as stream:
        for row in read_rows(path):
            if source(row, encode_long):
                symbols.encode(row)
                count += 1
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=stream)
    temp.replace(path)
    if count:
        end["redaction"].update(public_outputs=SCHEMA, encoded_requests=count)
    end["raw_sha256"] = bench.sha(path)
    atomic_json(folder/"complete.json", end)


def physical(directory, raw, coverage):
    """Repeat dynamic_audit's per-launch checks and join the independent QSA witness."""
    trace = defaultdict(list)
    allowed = set(dynamic_audit.SHAPES + dynamic_audit.SETTINGS) | {
        "rid", "step", "completed", "previous", "correct_total", "confidence", "confidence_step",
        "width", "graph_width", "qsa_covered", "qsa_graph_width"}
    for event in read_rows(directory/"verify.jsonl"):
        require(set(event) <= allowed, "unexpected verification trace field")
        if coverage is not None:
            require(event["qsa_graph_width"] == event["width"] and
                    event["qsa_covered"] is coverage[event["rid"]], "QSA graph route or width mismatch")
        trace[event["rid"]].append(event)
    records, used = [], set()
    totals, auxiliary = Counter(), Counter()
    for row in read_rows(raw):
        rid = row["meta"]["id"]
        require(rid not in used, "duplicate request in verification ledger")
        used.add(rid)
        audit = dynamic_audit.audit_request(row["meta"], trace.pop(rid, []))
        records.append(dict(rid=rid, role=row["role"], id=row["id"], trial=row["trial"], **audit))
        (totals if row["role"] == "measure" else auxiliary).update(audit)
    require(totals["launched"] > 0, "empty physical verification ledger")
    return dict(requests=sum(r["role"] == "measure" for r in records), counts=dict(totals),
                checked_warmup_and_boundary=dict(auxiliary), records=records,
                other_trace_requests=len(trace), other_trace_rows=sum(
                    event["width"] for group in trace.values() for event in group))


def routes(root, original=None):
    for label in factorial.CELLS:
        directory = root/label
        src = original/label if original else directory
        raw = directory/"greedy/raw.jsonl"
        code = bench.load(directory/"greedy/manifest.json")["hardware"]["engine_source"]
        witnesses = (("coverage.jsonl", "routes.json", "variant/cover_qsa.py" in code),
                     ("verify.jsonl", "physical.json", "variant/dynamic" in code))
        coverage = None
        for trace, summary, enabled in witnesses:
            require(enabled == (src/trace).is_file(), f"missing or unexpected {label}/{trace}")
            if not enabled:
                continue
            if original:
                shutil.copyfile(src/trace, directory/trace)
            if trace == "coverage.jsonl":
                coverage = {}
                for r in read_rows(directory/trace):
                    require(set(r) == {"rid", "prompt", "cap", "covered"} and type(r["covered"]) is bool,
                            "unexpected QSA trace fields")
                    coverage[r["rid"]] = r["covered"]
                data = cover_qsa.audit(directory/trace, raw)
            else:
                data = physical(directory, raw, coverage)
            if not original or (src/summary).is_file():
                require(bench.load(src/summary) == data, f"trace disagrees with {label}/{summary}")
            if original:
                atomic_json(directory/summary, data)


def reports(root, spec):
    if spec["layout"] == "engine":
        return {"factorial.json": factorial.summarize(root, spec["iterations"])}
    return {f"report-{phase}.json": report.compare(
        root, spec["modes"], phase, spec["baseline"], spec["candidate"], spec["iterations"])
        for phase in spec["phases"]}


def equivalent(before, after):
    """Only the new ledger hashes and the labels at mismatch locations may differ."""
    normalized = deepcopy(before)
    for key, report_data in normalized.items():
        if key == "factorial.json":
            report_data["evidence"]["ledgers"] = after[key]["evidence"]["ledgers"]
        if key == "report-greedy.json":
            for mode, parity in report_data["greedy_parity"].items():
                encoded = after[key]["greedy_parity"][mode]["mismatches"]
                for a, b in zip(parity["mismatches"], encoded, strict=True):
                    for field in ("own_token", "baseline_token"):
                        require((a[field] is None) == (b[field] is None), "mismatch length changed")
                        a[field] = b[field]
    require(normalized == after, "metrics, distributions or per-request comparisons changed")


def version_policy(root, spec):
    formats = {(bench.load(root/label/"manifest.json").get("freeze") or {}).get("format")
               for label in entries(spec)}
    require(len(formats) == 1, "mixed freeze formats")
    return dict(spec, encode_long=spec["encode_long"] or str(formats.pop()).endswith("/v2"))


def verify(root, original=None):
    root = Path(root)
    proof = bench.load(root/"encoding.json")
    spec = plan(**proof["plan"])
    require(proof["schema"] == SCHEMA and proof["files"] == inventory(root), "release inventory differs")
    require(spec == version_policy(root, spec), "missing mandatory long-document protection")
    checked = profile(root, spec)
    require(checked == proof["ledgers"] and receipts(root, spec, checked) == proof["review"],
            "source receipt, equality classes or audit changed")
    if original:
        require(profile(original, spec, original=True) == checked, "private ledger or equality classes changed")
        for arm, echo in echoes(original, spec).items():
            require(echo == bench.load(root/arm/"echo.json"), "echo audit differs from original")
    if spec["layout"] == "engine":
        routes(root)
    for name, data in reports(root, spec).items():
        require(bench.load(root/name) == data, f"cannot reproduce {name}")
    return proof


def stage_ledger(root, stage, spec):
    """Rebuild the earlier public_copy layout inside a private temporary directory."""
    if spec["layout"] == "engine":
        for arm in factorial.ENGINES:
            report.public_copy(root/arm, stage/arm, factorial.DRAFTS, "greedy")
        routes(stage, original=root)
    else:
        for phase in spec["phases"]:
            report.public_copy(root, stage, spec["modes"], phase)
    for arm, data in echoes(root, spec).items():
        atomic_json(stage/arm/"echo.json", data)
    before = reports(stage, spec)
    for name, value in before.items():
        if (root/name).exists():
            require(bench.load(root/name) == value, f"stale original {name}")
    return before


def export(root, out, spec):
    root, out = Path(root).resolve(), Path(out).resolve()
    require(not any(out.is_relative_to(root/k) for k in entries(spec)),
            "choose a destination outside the input ledgers")
    spec = version_policy(root, spec)
    if out.exists() and any(out.iterdir()):
        require((out/"encoding.json").is_file(), "destination already contains a different export")
        result = verify(out, original=root)
        require(result["plan"] == spec, "existing export has a different plan")
        return result
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)/"public"
        symbols = Symbols()
        signatures = profile(root, spec, original=True, symbols=symbols)
        before = stage_ledger(root, stage, spec)
        for label in entries(spec):
            recode(stage/label, symbols, spec["encode_long"])
        del symbols
        require(signatures == profile(stage, spec), "changed fields or broken position-level equality")
        after = reports(stage, spec)
        equivalent(before, after)
        for name, data in after.items():
            atomic_json(stage/name, data)
        proof = dict(schema=SCHEMA, plan=spec, ledgers=signatures, review=receipts(stage, spec, signatures),
                     output_sha256="SHA-256 of original signed int64 little-endian output IDs, including EOS.",
                     output_ids="Question-local random comparison labels for every encoded row across this export. "
                                "Two reserved stop labels are exchanged. Other rows retain the original output.",
                     equality="Shared first-occurrence classes preserve every within-question token equality. "
                              "The private symbol tables were discarded.",
                     attribution="data/benchmark-notices.md", files=inventory(stage))
        atomic_json(stage/"encoding.json", proof)
        stage.replace(out)
    return proof


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, help="Complete private ledgers, optional for public verification")
    p.add_argument("--out", type=Path, help="Fresh public directory, defaults to ROOT/public")
    p.add_argument("--verify", type=Path, help="Replay an existing encoded export")
    p.add_argument("--layout", choices=("engine", "bench"), default="engine")
    p.add_argument("--phase", choices=(*bench.PHASES, "all"))
    p.add_argument("--modes", nargs="+")
    p.add_argument("--baseline", default="ar")
    p.add_argument("--candidate", default="candidate")
    p.add_argument("--iterations", type=int, default=2000)
    p.add_argument("--encode-long", action="store_true", help="Also encode long documents. Mandatory for v2.")
    p.add_argument("--audit-only", action="store_true", help="Report echo coverage and stop before export")
    a = p.parse_args(argv)
    if a.verify:
        require(not a.out and not a.audit_only, "--verify reads an existing export")
        proof = verify(a.verify, a.root)
    else:
        if not a.root:
            p.error("provide --root or --verify")
        phases = [a.phase] if a.phase and a.phase != "all" else None
        spec = plan(a.layout, phases, a.modes, a.baseline, a.candidate, a.iterations, a.encode_long)
        if a.audit_only:
            spec = version_policy(a.root, spec)
            signatures = profile(a.root, spec, original=True)
            with tempfile.TemporaryDirectory() as tmp:
                for arm, data in echoes(a.root, spec).items():
                    path = Path(tmp)/arm/"echo.json"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    atomic_json(path, data)
                print(json.dumps(receipts(Path(tmp), spec, signatures), indent=2))
            return
        proof = export(a.root, a.out or a.root/"public", spec)
    print(json.dumps(dict(schema=proof["schema"], ledgers=len(proof["ledgers"]),
                          review=proof["review"]), indent=2))


if __name__ == "__main__":
    main()
