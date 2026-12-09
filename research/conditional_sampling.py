"""Compare the next sampled token at identical generated prefixes on the two probes."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import random


SEED = 2026120922
MODES = ("ar", "candidate", "original")


def strata(a, b):
    """Weight each common first token by the number of draws the two arms overlap on."""
    def index(draws):
        groups = defaultdict(list)
        for first, second in draws:
            groups[first].append(second)
        return groups

    left, right = index(a), index(b)
    result = []
    for prefix in sorted(left.keys() & right.keys()):
        x, y = left[prefix], right[prefix]
        result.append((prefix, x, y))
    return result


def compare(a, b, iterations=9999):
    if not a or len(a) != len(b) or iterations < 1:
        raise ValueError("need balanced nonempty arms and a positive permutation count")
    rng = random.Random(SEED)
    totals = [0.] * (iterations + 1)
    overlap = 0
    details = []
    for prefix, x, y in strata(a, b):
        n, m = len(x), len(y)
        w = min(n, m)
        overlap += w
        pool = x + y
        count = Counter(pool)
        for i in range(iterations + 1):
            chosen = Counter(x if i == 0 else rng.sample(pool, n))
            distance = sum(abs(chosen[t] * (m+n) - c*n) for t, c in count.items()) / (2*m*n)
            totals[i] += w * distance
            if i == 0:
                details.append(dict(prefix=prefix, left=n, right=m, tv=distance))
    if not overlap:
        raise ValueError("no common first token")
    ge = sum(x >= totals[0] - 1e-10 for x in totals[1:])
    return dict(overlap=overlap, draws_per_arm=len(a), conditional_tv=totals[0]/overlap,
                null_mean_tv=sum(totals[1:])/(iterations*overlap),
                permutation_p=(ge+1)/(iterations+1), strata=details)


def analyze(root):
    result = {"seed": SEED, "permutations": 9999, "source_sha256": {}, "comparisons": []}
    groups = defaultdict(dict)
    prompts = {}
    for mode in MODES:
        data = (root/mode/"distribution/raw.jsonl").read_bytes()
        result["source_sha256"][mode] = sha256(data).hexdigest()
        for line in data.splitlines():
            record = json.loads(line)
            if record["role"] != "measure":
                continue
            key = record["id"]
            trial = record["trial"]
            signature = (record["prompt_sha256"], record["params"], record["input_tokens"])
            if prompts.setdefault(key, signature) != signature or trial in groups[mode, key]:
                raise ValueError("changed prompt, sampling parameters or repeated trial")
            first, second = record["output_ids"]
            groups[mode, key][trial] = (first, second)
    if set(prompts) != {"probe-zh", "probe-en"}:
        raise ValueError("expected two fixed probes")
    for key in sorted(prompts):
        arms = {}
        for mode in MODES:
            group = groups[mode, key]
            if set(group) != set(range(512)):
                raise ValueError("incomplete sample")
            arms[mode] = [group[t] for t in range(512)]
        for left, right in combinations(MODES, 2):
            test = compare(arms[left], arms[right], result["permutations"])
            result["comparisons"].append(dict(probe=key, left=left, right=right, **test))
    p = 0.
    tests = result["comparisons"]
    for i, t in enumerate(sorted(tests, key=lambda d: d["permutation_p"])):
        p = max(p, min(1., (len(tests)-i)*t["permutation_p"]))
        t["holm_p"] = p
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("evidence/sampling-followup"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    text = json.dumps(analyze(args.root), indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.write_text(text)
    else:
        print(text, end="")
