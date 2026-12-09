"""Recompute the online decision and bind each timed alias to its exported weights."""
import argparse
import json
import math
from pathlib import Path

from bench import load, sha
from common import ROOT
from select_online import choose


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def compare_decisions(computed, published):
    """Allow two ULPs only on geometric aggregates computed with platform libm."""
    # Elementwise ratios are formed directly from identical integer counts. Keep
    # them exact, together with the ordering, draw settings and every digest.
    differences = []

    def visit(a, b, path):
        require(type(a) is type(b), f"changed type at {path}")
        if isinstance(a, dict):
            require(a.keys() == b.keys(), f"changed keys at {path}")
            for k in a:
                visit(a[k], b[k], (*path, k))
        elif isinstance(a, list):
            require(len(a) == len(b), f"changed list at {path}")
            for i, x in enumerate(a):
                visit(x, b[i], (*path, i))
        elif a != b:
            metric = {"speed", "al", "score"}
            aggregated = path[:1] == ("candidates",) and (
                (len(path) == 3 and path[2] in metric)
                or (len(path) == 5 and path[2] == "paired_95_intervals" and path[3] in metric))
            require(aggregated and isinstance(a, float) and math.isfinite(a) and math.isfinite(b)
                    and abs(a - b) <= 2 * min(math.ulp(a), math.ulp(b)), f"decision differs at {path}")
            differences.append(dict(field=".".join(map(str, path)), computed=a, published=b))

    visit(computed, published, ())
    return differences


def check(root, records, proof, stage, *, release=False):
    plan = {r["alias"]: r for r in load(ROOT / "configs/finalists.json") if r["stage"] <= stage}
    decision = choose(records, list(plan))
    differences = compare_decisions(decision, load(proof))
    for name, item in decision["candidates"].items():
        folder = root / plan[name]["evidence"]
        audit = load(folder / "roundtrip.json")
        require(audit["bitwise_equal"] and not audit["config_differences"] and audit["tensors"] == 81
                and audit["export_sha256"] == item["weights"]
                and sha(folder / "serving/config.json") == item["config"], "changed export " + name)
        recipe = folder / "blend.json"
        if recipe.is_file():
            blend = load(recipe)
            require(blend["candidate_sha256"] == item["weights"]
                    and blend["roundtrip_sha256"] == sha(folder / "roundtrip.json")
                    and sum(blend[k]["step"] for k in ("left", "right")) == plan[name]["step"],
                    "changed blend " + name)
            for side in ("left", "right"):
                parent = blend[side]
                hits = [k for k, other in decision["candidates"].items() if other["weights"] == parent["model_sha256"]]
                require(len(hits) == 1, "missing or ambiguous input " + name)
                origin = root / plan[hits[0]]["evidence"]
                require(parent["run_sha256"] == sha(origin.parent / "run.json")
                        and parent["roundtrip_sha256"] == sha(origin / "roundtrip.json"),
                        "different source run " + name)
    winner = plan[decision["winner"]]
    if release:
        location = root / "release"
        if load(location / "candidate.lock.json").get("panel") == "independent":
            location = root / "initial-release"
        lock = load(location / "candidate.lock.json")
        receipt = load(location / "freeze.json")
        require(lock["candidate_sha256"] == decision["candidate_sha256"] == receipt["candidate_sha256"]
                and lock["config_sha256"] == decision["config_sha256"] == receipt["config_sha256"]
                and lock["validation_selection"]["sha256"] == sha(proof)
                and lock["step"] == winner["step"]
                and receipt["lock_sha256"] == sha(location / "candidate.lock.json"),
                "release does not match the decision")
    return dict(winner=winner["alias"], checkpoint=winner["checkpoint"], step=winner["step"],
                sha256=decision["candidate_sha256"], candidates=len(plan), release_checked=release,
                aggregate_roundoff=differences)


if __name__ == "__main__":
    stages = sorted({row["stage"] for row in load(ROOT / "configs/finalists.json")})
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence", type=Path, default=ROOT / "evidence")
    p.add_argument("--records", type=Path, help="defaults to <evidence>/online")
    p.add_argument("--stage", type=int, choices=stages, help="audit a past shortlist without the release")
    a = p.parse_args()
    name = "selection.json" if a.stage is None else f"selection-{a.stage}.json"
    print(json.dumps(check(a.evidence, a.records or a.evidence/"online", a.evidence/"online"/name,
                           a.stage or stages[-1], release=a.stage is None), indent=2))
