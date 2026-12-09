"""Compare target logprob traces on a common, non-test, two-token continuation."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path


MODES = ("ar", "candidate", "original")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def marginal(scores):
    """Pool the mean probabilities on common IDs. Collapse every other ID into one bin."""
    common = sorted(set.intersection(*(set(dict(x["top"])) for rows in scores.values() for x in rows)))
    if not common:
        raise ValueError("empty common support")
    groups, means = {}, {}
    for mode, records in scores.items():
        probabilities = [dict((k, math.exp(v)) for k, v in x["top"]) for x in records]
        mean = [math.fsum(p[k] for p in probabilities)/len(records) for k in common]
        if sum(mean) > 1+1e-5:
            raise ValueError("impossible probability mass")
        means[mode] = mean+[1-sum(mean)]
        groups[mode] = dict(n=len(records), common_mass=sum(mean), mean_on_common_ids=mean,
                            chosen_outside_top32=sum(x["chosen"] not in p for x, p in zip(records, probabilities)),
                            max_chosen_logprob_error=max((abs(dict(x["top"])[x["chosen"]]-x["logprob"])
                                for x in records if x["chosen"] in dict(x["top"])), default=None))
    contrasts = {}
    for a, b in combinations(scores, 2):
        diff = [v-u for u, v in zip(means[a], means[b])]
        idx = max(range(len(common)), key=lambda j: abs(diff[j]))
        contrasts[a+"__"+b] = dict(coarse_tv=sum(map(abs, diff))/2, largest_shared_shift_id=common[idx],
                                    mean_left=means[a][idx], mean_right=means[b][idx], change=diff[idx])
    return dict(common_ids=common, groups=groups, contrasts=contrasts)


def analyze(root, source):
    data, counts, result = {}, {}, {}
    prompts = ("probe-zh", "probe-en")
    for mode in MODES:
        folder = source/mode/"distribution"
        manifest = json.loads((folder/"manifest.json").read_bytes())
        trace = json.loads((root/(mode+".json")).read_bytes())
        assert trace["source_manifest"] == digest(folder/"manifest.json")
        assert trace["script"] == digest(Path(__file__).with_name("sampling_scores.py"))
        assert trace["mode"] == mode and trace["server_sha256"] == manifest["server_json_sha256"]
        assert trace["draft_sha256"] == manifest["draft_sha256"]
        assert len(trace["rows"]) == 256
        data[mode] = {(x["prompt"], x["trial"]): x for x in trace["rows"]}
        assert set(data[mode]) == {(key, i) for key in prompts for i in range(128)}
        for row in data[mode].values():
            assert row["verify"] == int(mode != "ar")
            for s in (row["first"], row["second"]):
                assert len(dict(s["top"])) == 32 and all(math.isfinite(v) for _, v in s["top"])
        for line in (folder/"raw.jsonl").read_bytes().splitlines():
            row = json.loads(line)
            if row["role"] == "measure":
                assert row["params"] == trace["params"]
                counts.setdefault(row["id"], Counter()).update(row["output_ids"][:1])
    for key in prompts:
        assert sum(counts[key].values()) == 512*len(MODES)
        prefix = counts[key].most_common(1)[0][0]
        groups = {m: [v for (p, t), v in data[m].items() if p == key] for m in MODES}
        assert len({x["prefix_hash"] for v in groups.values() for x in v}) == 1
        first = {m: [x["first"] for x in v] for m, v in groups.items()}
        second = {m: [x["second"] for x in v if x["first"]["chosen"] == prefix] for m, v in groups.items()}
        result[key] = dict(modal_first=prefix, first=marginal(first), second=marginal(second))
    return dict(traces={m: digest(root/(m+".json")) for m in MODES}, estimates=result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("evidence/sampling-scores"))
    p.add_argument("--source", type=Path, default=Path("evidence/sampling-followup"))
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    content = json.dumps(analyze(args.root, args.source), sort_keys=True, indent=2) + "\n"
    if args.out:
        args.out.write_text(content)
    else:
        print(content, end="")
