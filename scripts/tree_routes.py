"""Pair each tree route with the exact same requests from the ordinary linear engine."""
import argparse
from pathlib import Path

import bench
from bench_report import completed, paired, summarize
from branch_tree import eligible
from common import atomic_json
from runtime_contrasts import PROMPT_FIELDS
from variant_report import checked


def compare(trial, control, draws=2000):
    a, x, ex = checked(trial)
    b, y, ey = checked(control)
    if list(x) != list(y) or not all(a[k] == b[k] for k in (
            "draft_sha256", "draft_config_sha256", "seed_policy", "prewarm", "resolved",
            "schedule_sha256", "target")):
        raise ValueError("the route comparison requires the same draft, target and schedule")
    def hardware(m):
        return {k:v for k,v in m["hardware"].items() if k != "engine_source"}
    if hardware(a) != hardware(b) or ex["raw_sha256"] == ey["raw_sha256"]:
        raise ValueError("need independent measurements on the same host")
    out = dict(trial=ex["raw_sha256"],control=ey["raw_sha256"],draws=draws,groups={})
    groups = {"all":list(x)}
    for key, r in x.items():
        if not all(r.get(k) == y[key].get(k) for k in PROMPT_FIELDS):
            raise ValueError("prompt mismatch")
        small = eligible(bench.input_count(r), r["params"]["max_new_tokens"])
        if small != (r["tree"]["route"] == "tree"):
            raise ValueError("tree eligibility mismatch")
        groups.setdefault(r["tree"]["route"],[]).append(key)
    for name, keys in groups.items():
        out["groups"][name] = dict(trial=summarize([x[k] for k in keys]),
                                   control=summarize([y[k] for k in keys]),
                                   paired=paired(sorted(keys),x,y,draws))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trial",type=Path,required=True)
    p.add_argument("--control",type=Path,default=Path("evidence/engine/plain/MixEarly/greedy"))
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    result=compare(args.trial,args.control)
    atomic_json(args.out,result)
    for key,v in result["groups"].items():
        print(key,v["trial"]["requests"],v["trial"]["tokens_s"],v["control"]["tokens_s"],
              v["paired"]["speedup_ci95"])
