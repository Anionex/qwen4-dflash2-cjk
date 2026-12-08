"""Reduce Mac benchmark JSONL. Pool counts and times within each trial."""
from collections import defaultdict
import statistics


def pooled(rows):
    def total(k):
        return sum(r[k] for r in rows)
    n, cycles, proposed = total("output"), total("cycles"), total("proposed")
    return dict(calls=len(rows), output=n, cycles=cycles, proposed=proposed, accepted=total("accepted"),
                e2e_s=total("e2e_s"), e2e_tps=n/total("e2e_s"),
                decode_tps=(n-len(rows))/total("decode_s") if total("decode_s") else None,
                al=n/cycles if cycles and proposed else None,
                acceptance=total("accepted")/proposed if proposed else None)


def divergence(ref, row, audit):
    a, b = ref["output_ids"], row["output_ids"]
    first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    diff = dict(id=row["id"], mode=row["mode"], trial=row["trial"], first_diff=first,
                lang=row["lang"], scenario=row["scenario"], ar_id=a[first:first+1], mode_id=b[first:first+1])
    if audit and 0 < first < min(len(a), len(b)):
        for name, source in (("ar", ref), ("mode", row)):
            best = source["greedy_audit"][first-1]
            if best["pos"] != source["prompt"] + first or best["token"] != source["output_ids"][first]:
                raise ValueError("audit row does not correspond to the first divergence")
            diff[name + "_scores"] = dict(**best, margin=best["score"] - best["runner_score"])
        x, y = diff["ar_scores"], diff["mode_scores"]
        diff["swapped_top_two"] = x["runner"] == y["token"] and y["runner"] == x["token"]
        diff["finding"] = "different target argmax at equal prefix" if min(x["margin"], y["margin"]) > 0 else "tie possible"
    elif audit:
        diff["finding"] = "prefill or length difference, no paired decode logits"
    return diff


def report(rows, audit=False):
    reference, groups, parity = {}, defaultdict(lambda: defaultdict(list)), []
    signatures, first_trial, repeated = set(), {}, []
    for r in rows:
        key = (r["id"], r["trial"])
        signature = (r["mode"], *key)
        if signature in signatures:
            raise ValueError("duplicate result")
        signatures.add(signature)
        if r["mode"] == "ar":
            reference[key] = r
        if r["trial"] == 1:
            first_trial[r["mode"], r["id"]] = r
        for name in ("all", "lang/" + r["lang"], "scenario/" + r["scenario"],
                     f'{r["lang"]}/{r["scenario"]}'):
            groups[name, r["mode"]][r["trial"]].append(r)
    modes = {r["mode"] for r in rows}
    if not rows or len(rows) != len(reference) * len(modes):
        raise ValueError("missing paired results")
    for r in rows:
        ref = reference.get((r["id"], r["trial"]))
        first = first_trial.get((r["mode"], r["id"]))
        if not ref or not first or not all(ref[k] == r[k] == first[k] for k in ("input_sha256", "lang", "scenario")):
            raise ValueError("unequal inputs")
        if ref["output_ids"] != r["output_ids"]:
            parity.append(divergence(ref, r, audit))
        if first["output_ids"] != r["output_ids"]:
            repeated.append(dict(id=r["id"], trial=r["trial"], mode=r["mode"]))
    if not all(len(first_trial) == sum(r["trial"] == trial for r in rows) for trial in {r["trial"] for r in rows}):
        raise ValueError("incomplete repeat")
    result = dict(audit_only=audit, greedy_differences_vs_ar=parity, differences_vs_first_trial=repeated)
    if audit:
        result["retained_rows_checked"] = sum(len(r["greedy_audit"]) for r in rows)
        result["emitted_decode_tokens_checked"] = sum(r["output"]-1 for r in rows)
        result["calls"] = len(rows)
        pairs = identical = 0
        for row in rows:
            if row["mode"] == "ar":
                continue
            ref = reference[row["id"], row["trial"]]
            if ref["output_ids"][0] != row["output_ids"][0]:
                continue
            n = min(ref["output"], row["output"]) - 1
            for left, right in zip(ref["greedy_audit"][:n], row["greedy_audit"][:n], strict=True):
                pairs += 1
                identical += left == right
                if left["token"] != right["token"]:
                    break
        result["equal_prefix_score_pairs"] = pairs
        result["matching_exported_top_two"] = identical
        return result
    summary = {}
    for (group, mode), trials in sorted(groups.items()):
        runs = [pooled(trials[k]) for k in sorted(trials)]
        combined = [r for trial in trials.values() for r in trial]
        row = dict(runs=runs, pooled=pooled(combined),
                   outputs_equal_to_ar=sum(r["output_ids"] == reference[r["id"], r["trial"]]["output_ids"]
                                           for r in combined),
                   repeats_equal_to_first=sum(r["output_ids"] == first_trial[mode, r["id"]]["output_ids"]
                                              for r in combined if r["trial"] != 1),
                   repeat_comparisons=sum(r["trial"] != 1 for r in combined))
        for key in ("e2e_tps", "decode_tps", "al"):
            series = [q[key] for q in runs if q[key] is not None]
            if series:
                row[key] = dict(mean=statistics.mean(series), min=min(series), max=max(series),
                                sd=statistics.stdev(series) if len(series) > 1 else None)
        summary.setdefault(group, {})[mode] = row
    for cell in summary.values():
        for mode, row in cell.items():
            if "original" in cell:
                base = cell["original"]["pooled"]
                for metric in ("e2e_tps", "al"):
                    current = row["pooled"][metric]
                    if current is not None and base[metric]:
                        row[metric]["delta_vs_original_pct"] = 100*(current/base[metric]-1)
    return dict(groups=summary, **result)
