"""Check equal output lengths and decompose changes in visible AL after the freeze."""
import argparse
from pathlib import Path
import sys

import numpy as np
from bench import load, sha, locked_draft
from bench_report import compare, completed
from common import ROOT, atomic_json

sys.path.insert(0, str(ROOT / "research/flores200"))
from survival import tally, terms, contrast, interval


MODES = ("original", "incoai", "candidate")
DRAWS, SEED = 5000, 2026120919


def sample(rows):
    return tally([dict(trial=r["trial"], histogram=r["meta"]["spec_correct_drafts_histogram"],
                       verifies=r["audit"]["verify"], tail=r["audit"]["truncated_tail"],
                       accepted=r["meta"]["spec_num_correct_drafts"],
                       proposed=r["meta"]["spec_num_proposed_drafts"],
                       output_tokens=len(r["output_ids"]), elapsed_ns=r["elapsed_ns"]) for r in rows])


def account(runs, ids):
    n = len(ids)
    assert n > 1
    weights = np.vstack([np.ones(n, dtype=np.int64),
                         np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), size=DRAWS)])
    values, result = {}, {}
    for m, run in runs.items():
        data = np.array([sample([run[i, k] for k in range(3)]) for i in ids])
        totals = weights @ data
        v = values[m] = terms(totals)
        result[m] = dict(checks=int(totals[0, :8].sum()), output=int(totals[0, 8]),
                         seconds=totals[0, 9] / 1e9, histogram=totals[0, :8].tolist(),
                         survival=[interval(x) for x in v["survival"].T], al=interval(v["al"]),
                         ms_per_check=interval(v["ms"]), tps=interval(v["tps"]))
    changes = {}
    for m in MODES[:2]:
        a, b = values[m], values["candidate"]
        changes[m] = dict(contrast(a, b), relative_al=interval(b["al"] / a["al"]))
    return dict(prompts=n, ids=ids, modes=result, candidate_vs=changes)


def audit(root, seal):
    summary = compare(root, MODES, "greedy", "original", "candidate", 0)
    assert seal["panel"] == "independent" and not summary["settings_differences"]
    assert summary["split"] == "test" and summary["stopping"] == "natural_eos_or_cap"
    runs, sources = {}, {}
    for mode in MODES:
        folder = root / mode / "greedy"
        meta, run = completed(folder)
        expected = seal["candidate_sha256"] if mode == "candidate" else locked_draft(mode)[1]
        assert meta["draft_sha256"] == expected and meta["width"] == 8 and meta["freeze"] == seal
        assert meta["target"] == seal["teacher_revision"] and meta["prompts_sha256"] == seal["test_sha256"]
        assert len(run) == 600 and all(r["params"]["max_new_tokens"] == 128 for r in run.values())
        assert meta["hardware"] == summary["metadata"]["original"]["hardware"]
        runs[mode], sources[mode] = run, load(folder / "complete.json").get("redaction", {}).get(
            "source_raw_sha256", sha(folder / "raw.jsonl"))
    groups = {}
    for lang in ("zh", "ja", "ko", "en", "code"):
        ids = sorted({i for (i, _), r in runs["original"].items() if r["lang"] == lang})
        same = [i for i in ids if all(len(run[i, t]["output_ids"]) == 128
                                      for run in runs.values() for t in range(3))]
        groups[lang] = account(runs, ids)
        groups[lang + "/all_at_cap"] = account(runs, same)
        for m in MODES:
            ref = summary["groups"][lang]["metrics"][m]
            assert abs(ref["tokens_s"] - groups[lang]["modes"][m]["tps"][0]) < 1e-10
    return dict(groups=groups, sources=sources, seed=SEED, draws=DRAWS,
                metric="Counter survival before truncation. Boundary term accounts for prefill and stop.",
                cost="Elapsed time per verification includes all prefill and host work.",
                restriction="All-at-cap is descriptive. All three trials of all three weights returned 128 tokens.",
                interval="Point and paired prompt bootstrap 95% percentile bounds, unadjusted.",
                driver=sha(__file__), decomposition=sha(ROOT / "research/flores200/survival.py"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server", type=Path, required=True)
    p.add_argument("--freeze", type=Path, default=ROOT / "evidence/release/freeze.json")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    report = audit(a.server, load(a.freeze))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(a.out, report)
