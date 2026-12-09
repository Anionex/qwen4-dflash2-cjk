"""Compare two independently timed, identical Chinese prompt grids on the same accelerator."""
import argparse
from pathlib import Path

from bench import load, params, sha
from bench_report import completed, paired
from common import atomic_json, LOCK
from runtime_contrasts import metrics, PROMPT_FIELDS
from select_online import PROMPTS


def require(value, reason):
    if not value:
        raise ValueError(reason)


def checked(folder):
    manifest = load(folder/"manifest.json")
    require(manifest["prompts_sha256"] == PROMPTS and manifest["split"] == "validation"
            and manifest["phase"] == "greedy" and manifest["freeze"] is None
            and manifest["target"] == LOCK["teacher"]["revision"]
            and manifest["stopping"] == "natural_eos_or_cap" and manifest["width"] == 8
            and manifest["algorithm"] == "DFLASH", "expected greedy verification on registered validation")
    end = load(folder/"complete.json")
    require("redaction" in end, "use a published ledger")
    m, rows = completed(folder)
    require(m["hardware"]["gpu_uuid_hash"] and m["hardware"]["engine_source"]
            and m.get("prewarm") and m["resolved"]["max_running_requests"] == 1,
            "missing execution attributes")
    zh = {k: row for k, row in rows.items() if row["lang"] == "zh"}
    require(len(zh) == 87 and len({k[0] for k in zh}) == 29
            and all(r["params"] == params("greedy", 128, natural=True) for r in zh.values()),
            "incorrect Chinese validation grid")
    return m, zh, end


def compare(own, ref, *, allow_scheduler=False, draws=2000):
    a, x, ex = checked(own)
    b, y, ey = checked(ref)
    require(ex["redaction"]["source_raw_sha256"] != ey["redaction"]["source_raw_sha256"],
            "reused reference measurements")
    require([k for k in x] == [k for k in y], "changed prompt order")
    for key in x:
        require(all(x[key].get(k) == y[key].get(k) for k in PROMPT_FIELDS),
                "changed prompt or task")
    for field in ("seed_policy", "prewarm", "schedule_sha256", "target"):
        require(a[field] == b[field], f"changed {field}")
    hardware = lambda m: {k: v for k, v in m["hardware"].items() if k != "engine_source"}
    require(hardware(a) == hardware(b), "different accelerator or runtime")
    ar, br = a["resolved"], b["resolved"]
    changed = {k: [ar.get(k), br.get(k)] for k in sorted(set(ar) | set(br)) if ar.get(k) != br.get(k)}
    require(not changed or (allow_scheduler and list(changed) == ["disable_overlap_schedule"]),
            "changed resolved engine settings")
    same_draft = all(a[k] == b[k] for k in ("draft_sha256", "draft_config_sha256"))
    same_code = a["hardware"]["engine_source"] == b["hardware"]["engine_source"] and not changed
    scope = ("rerun" if same_code else "runtime") if same_draft else ("weights" if same_code else "combined")
    base = metrics(y, 8)
    actual = metrics(x, 8)
    contrast = paired(sorted(x), x, y, draws)
    def receipt(folder, m, ledger):
        return dict(mode=m["mode"], manifest_sha256=ledger["manifest_sha256"],
                    raw_sha256=ledger["raw_sha256"], weights=m["draft_sha256"],
                    complete_sha256=sha(folder/"complete.json"))
    return dict(scope=scope, split="validation", lang="zh", prompts=29, repeats=3, cap=128,
                schedule_sha256=a["schedule_sha256"], changed=changed, hardware=hardware(a),
                candidate=receipt(own, a, ex), reference=receipt(ref, b, ey),
                candidate_stats=actual, reference_stats=base, paired=contrast, draws=draws,
                caveat="Prompt bootstrap, no adjustment for search or run order. Proposal counts are "
                       "nominal for dynamic runs. Use the physical trace for the actual target width.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--own", required=True, type=Path, help="path to sanitized mode/greedy")
    p.add_argument("--ref", required=True, type=Path, help="paired sanitized mode/greedy")
    p.add_argument("--allow-scheduler", action="store_true", help="label an overlap switch as an engine change")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    result = compare(a.own, a.ref, allow_scheduler=a.allow_scheduler)
    atomic_json(a.out, result)
    print(result["scope"], result["candidate_stats"]["tokens_s"],
          result["candidate_stats"]["al"], result["paired"]["speedup"],
          result["paired"]["speedup_ci95"])
