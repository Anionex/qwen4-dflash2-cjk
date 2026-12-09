"""Recheck redacted Chinese validation runs and separate width, runtime and weight effects."""
import argparse
from pathlib import Path

from bench import load, params, sha
from bench_report import completed, paired, spread, summarize
from common import LOCK, ROOT, atomic_json
from select_online import PROMPTS


REGISTRATION = ROOT / "evidence/online/selection-4.json"  # first MixEarly decision
MODES = ("incoai", "MixEarly")
FLAGS = ("SGLANG_OPT_DFLASH_AUX_GRAPH", "SGLANG_OPT_DFLASH_COMMIT_METADATA")
WIDTH_FIELDS = ("speculative_dflash_block_size", "speculative_num_draft_tokens")
PROMPT_FIELDS = ("prompt_sha256", "input_tokens", "lang", "scenario", "suite", "benchmark")


def ledger(folder, batch, mode, registration):
    """Authenticate the validation split before opening the raw ledger."""
    m = load(folder / "manifest.json")
    if m["split"] != "validation" or m["freeze"] is not None:
        raise ValueError(f"expected validation only at {folder}")
    end = load(folder / "complete.json")
    if "redaction" not in end:
        raise ValueError(f"expected a redacted ledger at {folder}")
    if batch == "validation" and (m["prompts_sha256"] != PROMPTS or
            sha(folder / "manifest.json") != registration["manifest_sha256"][mode]):
        raise ValueError(f"changed original validation manifest for {mode}")
    m, rows = completed(folder)
    width = 4 if batch == "width4" else 8
    resolved = m["resolved"].copy()
    if (m["mode"] != mode or m["phase"] != "greedy" or m["algorithm"] != "DFLASH"
            or m["target"] != LOCK["teacher"]["revision"] or m["width"] != width
            or any(resolved.pop(k, None) != width for k in WIDTH_FIELDS)
            or m["stopping"] != "natural_eos_or_cap" or resolved["max_running_requests"] != 1
            or not m["hardware"].get("gpu_uuid_hash") or not m["hardware"].get("engine_source")):
        raise ValueError(f"wrong mode, target, hardware or verification width at {folder}")
    expected = (registration["candidates"]["MixEarly"]["weights"] if mode == "MixEarly"
                else LOCK["incoai"]["files"]["model.safetensors"]["sha256"])
    if m["draft_sha256"] != expected:
        raise ValueError(f"wrong draft weights at {folder}")
    settings = dict(resolved=resolved, hardware=m["hardware"], seed_policy=m["seed_policy"],
                    prewarm=m.get("prewarm"), target=m["target"])
    source = dict(width=width, draft_sha256=m["draft_sha256"], draft_config_sha256=m["draft_config_sha256"],
                  manifest_sha256=end["manifest_sha256"], raw_sha256=end["raw_sha256"],
                  server_json_sha256=m["server_json_sha256"],
                  schedule_sha256=m["schedule_sha256"], prompts_sha256=m["prompts_sha256"])
    return settings, source, rows


def metrics(rows, width):
    stats = summarize(list(rows.values()))
    hist = [0] * width
    for row in rows.values():
        for k, count in enumerate(row["meta"].get("spec_correct_drafts_histogram") or []):
            hist[k] += count
    if not stats["verifies"] or any(not t["verifies"] for t in stats["trials"]):
        raise ValueError("undefined per-verification time or AL")
    for group in [stats, *stats["trials"]]:
        group["e2e_ms_per_verify"] = group["seconds"] * 1000 / group["verifies"]
    stats.update(repeated_e2e_ms_per_verify=spread([t["e2e_ms_per_verify"] for t in stats["trials"]]),
                 accepted_histogram=hist, zero_fraction=hist[0]/stats["verifies"],
                 one_fraction=hist[1]/stats["verifies"], zero_or_one_fraction=sum(hist[:2])/stats["verifies"])
    return stats


def compare(validation, width4, plain=None, optimized=None, draws=2000):
    if draws < 1:
        raise ValueError("expected positive bootstrap draws")
    registration = load(REGISTRATION)
    known = load(ROOT / "evidence/pilot/runs/incoai/validation.json")["rows"]
    labels = {r["id"]: (r["lang"], r["scenario"]) for r in known}
    full = {(ident, trial) for ident in labels for trial in range(3)}
    zh = {k for k in full if labels[k[0]][0] == "zh"}
    if len(full) != 98 * 3 or len(zh) != 29 * 3:
        raise ValueError("unexpected validation inventory")
    records, runs, signatures, configs = {}, {}, {}, {}
    settings = None
    for batch, root in (("validation", validation), ("width4", width4),
                        ("plain", plain), ("optimized", optimized)):
        if root is None:
            continue
        modes = ("MixEarly",) if batch == "width4" else MODES
        for mode in modes:
            name = f"{batch}/{mode}"
            env, source, all_rows = ledger(root / mode / "greedy", batch, mode, registration)
            if any(source["raw_sha256"] == r["source"]["raw_sha256"] for r in runs.values()):
                raise ValueError(f"reused measurement ledger for {name}")
            if settings is None:
                settings = env
            if settings != env:
                raise ValueError(f"changed GPU, engine, prewarm or execution settings for {name}")
            cfg = source["draft_config_sha256"]
            if configs.setdefault(mode, cfg) != cfg or (mode == "MixEarly"
                    and cfg != registration["candidates"][mode]["config"]):
                raise ValueError(f"changed draft config for {name}")
            if all_rows.keys() != (full if batch == "validation" else zh):
                raise ValueError(f"wrong prompt or trial grid for {name}")
            for (ident, _), row in all_rows.items():
                sig = tuple(row.get(k) for k in PROMPT_FIELDS)
                if (labels[ident] != (row["lang"], row["scenario"]) or signatures.setdefault(ident, sig) != sig
                        or row["params"] != params("greedy", 128, natural=True)):
                    raise ValueError(f"changed prompt or sampling parameters for {name}")
            rows = {k: r for k, r in all_rows.items() if k in zh}
            records[name] = rows
            runs[name] = dict(source=source, source_prompts=len(all_rows) // 3,
                              metrics=metrics(rows, source["width"]))

    comparisons = []

    def add(kind, own, ref):
        a, b = records[own], records[ref]
        sa, sb = runs[own]["source"], runs[ref]["source"]
        if kind == "runtime" and sa["server_json_sha256"] != sb["server_json_sha256"]:
            raise ValueError(f"changed server configuration for {own} and {ref}")
        result = paired(sorted(zh), a, b, draws)
        ma, mb = runs[own]["metrics"], runs[ref]["metrics"]
        result.update(kind=kind, own=own, reference=ref,
                      different_batch=own.split("/")[0] != ref.split("/")[0],
                      same_chinese_order=list(a) == list(b),
                      same_full_schedule=sa["schedule_sha256"] == sb["schedule_sha256"],
                      identical_outputs=sum(a[k]["output_ids"] == b[k]["output_ids"] for k in zh),
                      e2e_ms_per_verify_delta_pct=100*(ma["e2e_ms_per_verify"]/mb["e2e_ms_per_verify"] - 1))
        if kind == "weights":
            result["targets"] = [dict(gain_pct=t, gap_pp=t-result["speed_delta_pct"],
                                      required_tokens_s=mb["tokens_s"]*(1+t/100),
                                      lower_ci_reaches_target=result["speedup_ci95"][0] >= 1+t/100)
                                 for t in (10, 20)]
        comparisons.append(result)

    add("weights", "validation/MixEarly", "validation/incoai")
    add("width", "width4/MixEarly", "validation/MixEarly")
    if plain:
        add("weights", "plain/MixEarly", "plain/incoai")
        add("width", "width4/MixEarly", "plain/MixEarly")
        for mode in MODES:
            add("rerun", f"plain/{mode}", f"validation/{mode}")
    if optimized:
        add("weights", "optimized/MixEarly", "optimized/incoai")
        if plain:
            for mode in MODES:
                add("runtime", f"optimized/{mode}", f"plain/{mode}")
    declared = {}
    if plain:
        declared["plain"] = dict(mode_order=list(MODES), flags=dict.fromkeys(FLAGS, 0))
    if optimized:
        declared["optimized"] = dict(mode_order=list(reversed(MODES)), flags=dict.fromkeys(FLAGS, 1))
    return dict(split="validation", language="zh", prompts=29, repeats=3, draws=draws, seed=20261209,
                settings=settings, registration_sha256=sha(REGISTRATION),
                declared_runtime=declared,
                notes=["Environment flags and mode order are supplied by the operator. Check the external logs.",
                       "Separate runs may differ in timing and prompt order. Validation interleaves 98 prompts.",
                       "Prompt-cluster intervals keep all three trials. No adjustment for selection or multiple contrasts.",
                       "Pooled milliseconds per verification include prefill and host time. Histograms precede tail trimming.",
                       "Only within-batch weight comparisons report signed target minus observed gain in percentage points."],
                runs=runs, comparisons=comparisons)


def table(report):
    print("run                     tok/s ± SD       AL ± SD        e2e ms/verify ± SD    0 / 1 / ≤1 drafts")
    for name, run in report["runs"].items():
        m = run["metrics"]
        values = "  ".join(f"{m[k]:6.2f} ± {m['repeated_'+k]['sd']:.2f}"
                           for k in ("tokens_s", "al", "e2e_ms_per_verify"))
        print(f"{name:22} {values}    {m['zero_fraction']:.1%} / {m['one_fraction']:.1%} / {m['zero_or_one_fraction']:.1%}")
    print("\ncontrast                                          tok/s change [95%]         AL change [95%]      gap to +10/+20 (pp)")
    for c in report["comparisons"]:
        intervals = []
        for key, ci in (("speed_delta_pct", "speedup_ci95"), ("al_delta_pct", "al_ratio_ci95")):
            lo, hi = c[ci]
            intervals.append(f"{c[key]:+.2f}% [{lo-1:+.2%}, {hi-1:+.2%}]")
        gaps = " / ".join(f"{t['gap_pp']:+.2f}" for t in c.get("targets", []))
        label = f"{c['kind']} {c['own']} / {c['reference']}"
        note = (" *" if c["different_batch"] else "") + (" †" if not c["same_chinese_order"] else "")
        print(f"{label:49} {'  '.join(intervals)}  {gaps}{note}")
    print("* Separate batches. † Different Chinese prompt order. Original validation interleaves 98 prompts.")
    print("Runtime flags and process order require external logs.")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--validation", type=Path, default=ROOT/"evidence/online")
    p.add_argument("--width4", type=Path, required=True)
    p.add_argument("--plain", type=Path)
    p.add_argument("--optimized", type=Path)
    p.add_argument("--draws", type=int, default=2000)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    report = compare(a.validation, a.width4, a.plain, a.optimized, a.draws)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(a.out, report)
    table(report)


if __name__ == "__main__":
    main()
