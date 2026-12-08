"""Select a tuned DFlash2 checkpoint using paired, full validation runs."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random

from bench import sha
from bench_report import completed, compare
from common import LOCK, ROOT, atomic_json
from rank_validation import WEIGHTS, weighted

PROMPTS = "bc9277f5945ee2db560b45d1e95da5a1d02c3839f3461cb7ad2c5d7e3bebee50"
REFERENCE = "incoai"


def aggregate(rows):
    """Keep all trials together. First-token-only requests contribute time but no AL."""
    cells, counts = defaultdict(list), defaultdict(Counter)
    for (ident, trial), row in rows.items():
        key = row["lang"], row["suite"], ident
        counts[key][trial] += 1
        v = row["audit"]["verify"]
        n = len(row["output_ids"])
        cells[key].append((n, row["elapsed_ns"], n if v else 0, v))
    first = next(iter(counts.values()))
    if first != Counter(range(len(first))) or any(v != first for v in counts.values()):
        raise ValueError("incomplete repeat grid")
    return {key: tuple(map(sum, zip(*values))) for key, values in cells.items()}, len(first)


def ratios(sample, source, ref):
    tokens, al = {}, {}
    for lang, choices in sample.items():
        a, t, b, v = map(sum, zip(*(source[k] for k in choices)))
        c, u, d, w = map(sum, zip(*(ref[k] for k in choices)))
        if not v or not w:
            raise ValueError("undefined acceptance length")
        tokens[lang], al[lang] = a * u / (t * c), b * w / (v * d)
    speed, length = weighted(tokens), weighted(al)
    return dict(speed=speed, al=length, score=math.sqrt(speed * length),
                speed_by_language=tokens, al_by_language=al)


def resample(own, ref, draws):
    if own.keys() != ref.keys():
        raise ValueError("changed prompt grid")
    cells, all_ids = defaultdict(list), defaultdict(list)
    for key in sorted(ref):
        cells[key[:2]].append(key)
        all_ids[key[0]].append(key)
    if all_ids.keys() != WEIGHTS.keys():
        raise ValueError("missing language or task group")
    result = ratios(all_ids, own, ref)
    rng = random.Random(42)
    distributions = {k: [] for k in ("score", "speed", "al")}
    for _ in range(draws):
        sample = defaultdict(list)
        for (lang, _suite), cell in cells.items():
            sample[lang].extend(rng.choices(cell, k=len(cell)))
        draw = ratios(sample, own, ref)
        for key in distributions:
            distributions[key].append(draw[key])
    result["paired_95_intervals"] = {
        key: [sorted(values)[int((draws - 1) * p)] for p in (0.025, 0.975)]
        for key, values in distributions.items()}
    return result


def choose(root, candidates, draws=2000):
    if not candidates or any(c.lower() in {*LOCK, "ar", "mtp"} for c in candidates):
        raise ValueError("expected a list of tuned draft aliases")
    modes = [REFERENCE, *candidates]
    # The common reducer authenticates records, counters and paired request parameters.
    comparison = compare(root, modes, "greedy", REFERENCE, candidates[0], 0)
    if comparison["settings_differences"]:
        raise ValueError("mismatched hardware or target settings")
    meta = comparison["metadata"]
    base = meta[REFERENCE]
    if (base["draft_sha256"] != LOCK[REFERENCE]["files"]["model.safetensors"]["sha256"]
            or base["target"] != LOCK["teacher"]["revision"] or base["split"] != "validation"
            or base["prompts_sha256"] != PROMPTS or base["freeze"] is not None
            or base["stopping"] != "natural_eos_or_cap" or base["width"] != 8):
        raise ValueError("wrong reference or evaluation plan")
    complete, scores = {}, {}
    known = json.loads((ROOT / "evidence/pilot/runs/incoai/validation.json").read_bytes())
    prompts = {row["id"]: (row["lang"], row["scenario"]) for row in known["rows"]}
    for label in modes:
        folder = root / label / "greedy"
        m, rows = completed(folder)
        if m["resolved"] != base["resolved"] or m["prewarm"] != base["prewarm"]:
            raise ValueError("draft execution settings changed")
        if ({k[0]: (r["lang"], r["scenario"]) for k, r in rows.items()} != prompts
                or len(prompts) != 98 or any(r["params"]["max_new_tokens"] != 128
                or r["params"]["temperature"] != 0 for r in rows.values())):
            raise ValueError("expected all fixed validation prompts with greedy cap 128")
        grouped, repeats = aggregate(rows)
        if repeats < 2:
            raise ValueError("repeat each validation request at least twice")
        complete[label] = sha(folder / "manifest.json")
        if label == REFERENCE:
            ref = grouped
            continue
        scores[label] = resample(grouped, ref, draws) | {
            "weights": m["draft_sha256"], "config": m["draft_config_sha256"]}
    ranking = sorted(candidates, key=lambda k: (-scores[k]["score"], -scores[k]["speed"], k))
    winner = ranking[0]
    return dict(split="validation", candidate_sha256=meta[winner]["draft_sha256"],
                config_sha256=meta[winner]["draft_config_sha256"], winner=winner,
                reference=REFERENCE, prompts_sha256=PROMPTS, prompts=len(prompts), repeats=repeats,
                weights=WEIGHTS, manifest_sha256=complete, ranking=ranking, candidates=scores,
                formula="Geometric mean of language-weighted speed and AL ratios against Inco AI.",
                interval="Paired prompt bootstrap within language and suite. No search correction.",
                draws=draws, seed=42)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--candidates", nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = choose(args.root, args.candidates)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.out, result)
    for name in result["ranking"]:
        z = result["candidates"][name]
        print(name, "speed", round(z["speed"], 5), "AL", round(z["al"], 5),
              "score", round(z["score"], 5), "paired 95%", z["paired_95_intervals"]["score"])
