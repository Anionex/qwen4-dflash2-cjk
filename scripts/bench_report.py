"""Audit completed SGLang runs and compare identical prompt/repetition pairs."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re
import shutil
import statistics
import tempfile

from bench import (PHASES, atomic_json, check_counts, check_dmtp_worker, input_count, load,
                   read_rows, sha, token_hash)
from common import DMTP_MODES
from train_groups import strata


def completed(folder):
    end = load(folder/"complete.json")
    meta = load(folder/"manifest.json")
    if meta["mode"].lower() in DMTP_MODES:
        check_dmtp_worker(end.get("dmtp_worker"))
    raw = folder/"raw.jsonl"
    if (sha(raw) != end["raw_sha256"]
            or sha(folder/"manifest.json") != end["manifest_sha256"]):
        raise ValueError(f"raw or manifest checksum changed: {folder}")
    rows = {}
    all_rows = list(read_rows(raw))
    if len(all_rows) != end["records"] or len(all_rows) != meta["requests"]:
        raise ValueError(f"incomplete run: {folder}")
    public = "redaction" in end
    if public and (end["redaction"].get("omitted_fields") != ["input_ids"] or
                   not re.fullmatch("[a-f0-9]{64}", end["redaction"].get("source_raw_sha256", ""))):
        raise ValueError("missing public log provenance")
    for i, row in enumerate(all_rows):
        if (row["seq"] != i or row["elapsed_ns"] <= 0 or public == ("input_ids" in row)
                or not re.fullmatch("[a-f0-9]{64}", row["prompt_sha256"])
                or (not public and row["prompt_sha256"] != token_hash(row["input_ids"])) or
                row["audit"] != check_counts(row, meta["width"])):
            raise ValueError(f"invalid record {folder}:{i}")
        if row["role"] != "measure":
            continue
        key = (row["id"], row["trial"])
        if key in rows:
            raise ValueError(f"duplicate request key {key}")
        rows[key] = row
    if not rows or len(rows) != end["measured"]:
        raise ValueError("no measurements or incomplete run")
    return meta, rows


def public_copy(root, out, modes, phase):
    """Export audited ledgers only, omitting prompt token sequences for all request roles."""
    for mode in modes:
        source, dest = root/mode/phase, out/mode/phase
        completed(source)
        end = load(source/"complete.json")
        if "redaction" in end:
            raise ValueError("expected the original full record for public export")
        dest.mkdir(parents=True)
        shutil.copyfile(source/"manifest.json", dest/"manifest.json")
        with (dest/"raw.jsonl").open("x", encoding="utf-8") as stream:
            for row in read_rows(source/"raw.jsonl"):
                row["input_tokens"] = input_count(row)
                del row["input_ids"]
                print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=stream)
        end["redaction"] = dict(omitted_fields=["input_ids"], source_raw_sha256=end["raw_sha256"],
                                source_complete_sha256=sha(source/"complete.json"))
        end["raw_sha256"] = sha(dest/"raw.jsonl")
        atomic_json(dest/"complete.json", end)


def group_keys(rows):
    groups = defaultdict(list)
    for key, row in rows.items():
        groups["all"].append(key)
        length = input_count(row) + len(row["output_ids"])
        lang, benchmark = row["lang"], row.get("benchmark")
        suite = row.get("suite") or ("public" if benchmark else "private")
        source = "public" if benchmark or suite == "public" else "private"
        names = list(strata(lang, row["scenario"], length))
        names.extend([source, lang + "/" + source, "suite:" + suite, lang + "/suite:" + suite])
        if lang in ("zh", "ja", "ko"):
            names.extend(["cjk", "cjk/" + source])
            names.extend("cjk/" + name for name in strata(lang, row["scenario"], length)
                         if name.startswith("context:"))
        if benchmark:
            names.extend(["benchmark:" + benchmark, lang + "/benchmark:" + benchmark])
        for group in dict.fromkeys(names):
            groups[group].append(key)
    return groups


def rate(rows):
    elapsed = sum(row["elapsed_ns"] for row in rows) / 1e9
    tokens = sum(len(row["output_ids"]) for row in rows)
    verifies = sum(row["audit"]["verify"] for row in rows)
    verified = [row for row in rows if row["audit"]["verify"]]
    verified_outputs = sum(len(row["output_ids"]) for row in verified)
    stops = sum(row["meta"]["finish_reason"]["type"] == "stop" for row in rows)
    return dict(outputs=tokens, seconds=elapsed, tokens_s=tokens/elapsed,
                input_tokens=sum(input_count(row) for row in rows), stopped_eos=stops,
                stopped_length=len(rows)-stops, mean_e2e_ms=elapsed*1000/len(rows),
                prefill_only_requests=sum(len(row["output_ids"]) == 1 for row in rows),
                verified_requests=len(verified), verified_outputs=verified_outputs,
                verifies=verifies, al=verified_outputs/verifies if verifies else None)


def spread(values):
    return dict(mean=statistics.mean(values), min=min(values), max=max(values),
                sd=statistics.stdev(values) if len(values) > 1 else None)


def summarize(rows):
    stats = rate(rows)
    if stats["verifies"]:
        good = sum(row["meta"].get("spec_num_correct_drafts", 0) for row in rows)
        proposed = sum(row["meta"].get("spec_num_proposed_drafts", 0) for row in rows)
        stats.update(accepted=good, proposed=proposed, acceptance_rate=good/proposed,
                     zero_accepted=(good == 0),
                     truncated_tail=sum(row["audit"]["truncated_tail"] for row in rows),
                     decode_only_tokens_per_verify=(stats["verified_outputs"]-stats["verified_requests"])
                                                   /stats["verifies"])
    by_trial, by_id = defaultdict(list), defaultdict(set)
    for r in rows:
        by_trial[r["trial"]].append(r)
        by_id[r["id"]].add(tuple(r["output_ids"]))
    trials = [rate(group) for _, group in sorted(by_trial.items())]
    ttft = [r["meta"].get("first_token_latency") for r in rows]
    return dict(**stats, requests=len(rows), prompts=len(by_id), trials=trials,
                repeated_tokens_s=spread([r["tokens_s"] for r in trials]),
                repeated_al=spread([r["al"] for r in trials if r["verifies"]]) if stats["verifies"] else None,
                prompts_with_output_changes=sum(len(s) > 1 for s in by_id.values()),
                mean_engine_ttft_ms=statistics.mean(ttft)*1000 if all(ttft) else None)


def parity(rows, baseline):
    mismatches = []
    for key, row in rows.items():
        a, b = row["output_ids"], baseline[key]["output_ids"]
        if a == b:
            continue
        pos = next((i for i, (x, y) in enumerate(zip(a,b)) if x != y), min(len(a), len(b)))
        mismatches.append(dict(id=key[0], trial=key[1], first_difference=pos,
                               own_token=a[pos] if pos < len(a) else None,
                               baseline_token=b[pos] if pos < len(b) else None,
                               own_length=len(a), baseline_length=len(b)))
    return dict(total=len(rows), identical=len(rows)-len(mismatches),
                first_token_differences=sum(v["first_difference"] == 0 for v in mismatches),
                length_differences=sum(v["own_length"] != v["baseline_length"] for v in mismatches),
                mismatches=mismatches)


def paired(keys, own, reference, iterations):
    """Cluster bootstrap paired prompts, keeping all repetitions in a cluster."""
    clusters, reps = defaultdict(lambda: [0]*8), defaultdict(lambda: [0]*4)
    for key in keys:
        a, b = own[key], reference[key]
        pair = clusters[key[0]]
        for j, row in enumerate((a, b)):
            pair[j] += row["elapsed_ns"]
            count = len(row["output_ids"])
            pair[j+2] += count
            pair[j+4] += row["audit"]["verify"]
            pair[j+6] += count if row["audit"]["verify"] else 0
            reps[key[1]][j] += row["elapsed_ns"]
            reps[key[1]][j+2] += count
    pairs = list(clusters.values())
    ta, tb, na, nb, va, vb, oa, ob = map(sum, zip(*pairs))
    speedup = na*tb/(nb*ta)
    results = dict(speedup=speedup, speed_delta_pct=100*(speedup-1),
                   latency_speedup=tb/ta, latency_delta_pct=100*(ta/tb-1),
                   paired_repeat_speedup=spread([a*y/(b*x) for x,y,a,b in reps.values()]),
                   paired_repeat_latency_speedup=spread([y/x for x,y,_,_ in reps.values()]),
                   faster_prompts=sum(x[0] < x[1] for x in pairs), prompts=len(pairs),
                   higher_throughput_prompts=sum(x[0]*x[3] < x[1]*x[2] for x in pairs),
                   al_delta_pct=(oa*vb/(ob*va)-1)*100 if va and vb else None,
                   speedup_ci95=None, latency_speedup_ci95=None, al_ratio_ci95=None)
    if len(pairs) > 1 and iterations:
        rng = random.Random(20261209)
        speeds, latencies, ratios = [], [], []
        for _ in range(iterations):
            x, y, a, b, v, w, p, q = map(sum, zip(*rng.choices(pairs, k=len(pairs))))
            speeds.append(a*y/(b*x))
            latencies.append(y/x)
            if v and w:
                ratios.append(p*w/(q*v))
        for seq, field in ((speeds, "speedup_ci95"), (latencies, "latency_speedup_ci95"),
                           (ratios, "al_ratio_ci95")):
            if seq:
                seq.sort()
                results[field] = [seq[int((len(seq)-1)*q)] for q in (0.025, 0.975)]
    return results


def permutation(a, b, iterations):
    """Two-sample randomization test of categorical total-variation distance."""
    n = len(a)
    if len(b) != n:
        raise ValueError("unbalanced distribution samples")
    pool = a + b
    totals = Counter(pool)

    def distance(values):
        observed = Counter(values)
        return sum(abs(2*observed[t]-count) for t, count in totals.items())

    d = distance(a)
    rng = random.Random(20261209)
    ge = sum(distance(rng.sample(pool, n)) >= d for _ in range(iterations))
    return dict(draws_per_mode=n, total_variation=d/(2*n), unique=len(totals),
                uninformative=len(totals) == 1, permutation_p=(ge+1)/(iterations+1))


def distribution(runs, baseline, iterations):
    tests = []
    for name, rows in runs.items():
        if name == baseline:
            continue
        for ident in sorted({key[0] for key in rows}):
            keys = sorted(k for k in rows if k[0] == ident)
            for slot in ("prefill", "post_prefill", "joint"):
                def sample(row):
                    ids = row["output_ids"]
                    return tuple(ids) if slot == "joint" else ids[int(slot == "post_prefill")]
                a, b = [[sample(data[k]) for k in keys] for data in (rows, runs[baseline])]
                tests.append(dict(mode=name, id=ident, slot=slot, **permutation(a, b, iterations)))
    adjusted = 0
    for index, test in enumerate(sorted(tests, key=lambda t: t["permutation_p"])):
        adjusted = max(adjusted, min(1, test["permutation_p"] * (len(tests)-index)))
        test.update(holm_p=adjusted, flagged=adjusted < 0.05)
    return dict(tests=tests, flagged=sum(t["flagged"] for t in tests),
                scope="Two-token draws on fixed independent prompts, Holm-adjusted permutation tests. "
                      "A nonsignificant result can miss smaller discrepancies.")


def compare(root, modes, phase, baseline, candidate, iterations):
    if len(set(modes)) != len(modes) or baseline not in modes or candidate not in modes:
        raise ValueError("modes must be distinct and include the baseline and candidate")
    if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name) for name in modes):
        raise ValueError("invalid mode label")
    metadata, runs = {}, {}
    for mode in modes:
        m, rows = completed(root/mode/phase)
        if m["mode"] != mode or m["phase"] != phase:
            raise ValueError("result folder and manifest disagree")
        metadata[mode], runs[mode] = m, rows
    ref = metadata[baseline]
    differences = {}
    for mode, meta in metadata.items():
        for key in ("split", "prompts_sha256", "freeze", "target", "schedule_sha256"):
            if ref[key] != meta[key]:
                raise ValueError(f"unpaired {mode}: {key} changed")
        if runs[mode].keys() != runs[baseline].keys():
            raise ValueError("different prompt/repetition keys")
        if ref["resolved"]["context_length"] != meta["resolved"]["context_length"]:
            raise ValueError("context length differs between modes")
        if ref.get("stopping") != meta.get("stopping"):
            raise ValueError("different stop policies")
        for k, a in runs[mode].items():
            b = runs[baseline][k]
            if (input_count(a) != input_count(b) or any(a.get(c) != b.get(c)
                    for c in ("params", "prompt_sha256", "lang", "scenario", "suite", "benchmark"))):
                raise ValueError(f"unpaired request {mode}: {k}")
        diff = [k for k, v in ref["resolved"].items() if not k.startswith("speculative_")
                and meta["resolved"].get(k) != v]
        if (any(k.lower() in DMTP_MODES for k in modes) and
                ref["hardware"].get("engine_source") != meta["hardware"].get("engine_source")):
            raise ValueError("DMTP comparison requires the same patched engine in all modes")
        if ref["hardware"] != meta["hardware"]:
            diff.append("hardware_or_engine_source")
        if diff:
            differences[mode] = diff
    report = dict(split=ref["split"], phase=phase, baseline=baseline, candidate=candidate,
                  stopping=ref.get("stopping", "fixed_length"),
                  settings_differences=differences, metadata=metadata)
    if phase == "distribution":
        return dict(**report, **distribution(runs, baseline, iterations))
    if phase == "greedy":
        report["greedy_parity"] = {k: parity(v, runs[baseline]) for k, v in runs.items() if k != baseline}
    report.update(groups={}, uncertainty="Paired prompt bootstrap keeping each prompt's trials together.",
                  public_scope="Custom prompts from selected public benchmark subsets measure decoding "
                               "speed and acceptance. No official task accuracy or leaderboard score.",
                  timing="Wall time around Engine.generate with tokenized inputs, including prefill, "
                         "decoding and host overhead. Output count includes the terminating EOS when present.",
                  ratios="Speedup compares aggregate output tokens per second. Latency speedup compares "
                         "aggregate reference time to candidate time. Faster prompts use lower latency.",
                  al="Total visible output tokens divided by total verifications, restricted to requests "
                     "with at least one verification. Decode-only AL also excludes the first output token.",
                  context_groups="Paired by baseline input plus actual baseline output length.",
                  bootstrap_draws=iterations)
    for group, keys in group_keys(runs[baseline]).items():
        metrics = {k:summarize([v[key] for key in keys]) for k, v in runs.items()}
        comparisons = {k:paired(keys, runs[candidate], rows, iterations)
                       for k, rows in runs.items() if k != candidate}
        report["groups"][group] = dict(metrics=metrics, candidate_vs=comparisons)
    return report


def publish(root, out, modes, phases, baseline, candidate, iterations):
    """Stage a self-contained copy and recompute every phase before making the copy visible."""
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("--public-out requires a fresh or empty directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as parent:
        staged = Path(parent)/"release"
        for phase in phases:
            expected = load(root/f"report-{phase}.json")
            public_copy(root, staged, modes, phase)
            actual = compare(staged, modes, phase, baseline, candidate, iterations)
            if actual != expected:
                raise ValueError(f"public report differs after replay: {phase}")
            atomic_json(staged/f"report-{phase}.json", actual)
        staged.replace(out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--modes", nargs="+", default=[
        "ar", "mtp", "original", "incoai", "candidate", "tc", "onpolicy", "be", "dmtp"])
    p.add_argument("--baseline", default="ar")
    p.add_argument("--candidate", default="candidate")
    p.add_argument("--phase", default="greedy", choices=(*PHASES, "all"))
    p.add_argument("--iterations", type=int, default=2000)
    p.add_argument("--public-out", type=Path,
                   help="Export checked raw ledgers without input_ids, then verify the replayed reports")
    args = p.parse_args(argv)
    if args.iterations < 1:
        p.error("--iterations must be positive")
    phases = PHASES if args.phase == "all" else (args.phase,)
    for phase in phases:
        report = compare(args.root, args.modes, phase, args.baseline, args.candidate, args.iterations)
        dest = args.root/f"report-{phase}.json"
        atomic_json(dest, report)
        print(dest, "settings differences", report["settings_differences"])
        if phase == "distribution":
            print("flagged tests", report["flagged"], "/", len(report["tests"]))
        else:
            for mode, m in report["groups"]["all"]["metrics"].items():
                print(mode, "tokens/s", round(m["tokens_s"], 3), "AL", m["al"])
            for mode, stats in report.get("greedy_parity", {}).items():
                print(mode, "identical", stats["identical"], "/", stats["total"])
    if args.public_out is not None:
        publish(args.root, args.public_out, args.modes, phases, args.baseline, args.candidate, args.iterations)
        print("Verified replay without input_ids at", args.public_out)


if __name__ == "__main__":
    main()
