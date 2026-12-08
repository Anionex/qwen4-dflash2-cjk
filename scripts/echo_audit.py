"""Screen private SGLang ledgers for exact prompt fragments in measured answers.

Example: python scripts/echo_audit.py work/validation --public-only --out echo.json

Lengths count token IDs, including any chat wrapper and terminal EOS. A match
can occur anywhere in the input. Coverage is the union of output positions in
matches at least --min-span long. Maxima are per request, fractions of summed
lengths are micro-averages. Repeated trials count separately. The threshold is
a review aid. This does not detect paraphrases or establish redistribution rights.
"""
import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re

from common import atomic_json, read_rows, token_hash


BENCHMARKS = {"MGSM", "GSM8K", "MMMLU", "KMMLU", "MT-Bench", "MBPP", "HumanEval"}
SUITES = {"original", "long", "private", "probe"}


def overlap(prompt, output, min_span):
    """Longest common substring and positions in any qualifying output span."""
    if min_span < 1:
        raise ValueError("min_span must be positive")
    # A suffix automaton handles repeated tokens without expanding matching
    # pairs. Each state represents substrings with the same set of end positions.
    edges, link, size = [{}], [-1], [0]
    last = 0
    for token in prompt:
        cur = len(edges)
        edges.append({})
        link.append(0)
        size.append(size[last] + 1)
        p, last = last, cur
        while p >= 0 and token not in edges[p]:
            edges[p][token] = cur
            p = link[p]
        if p < 0:
            continue
        q = edges[p][token]
        if size[q] == size[p] + 1:
            link[cur] = q
            continue
        clone = len(edges)
        edges.append(edges[q].copy())
        link.append(link[q])
        size.append(size[p] + 1)
        while p >= 0 and edges[p].get(token) == q:
            edges[p][token] = clone
            p = link[p]
        link[q] = link[cur] = clone

    state = run = longest = covered = last_end = 0
    for end, token in enumerate(output, 1):
        while state and token not in edges[state]:
            state = link[state]
            run = size[state]
        state = edges[state].get(token, 0)
        run = run + 1 if state else 0
        longest = max(longest, run)
        if run >= min_span:
            # The longest suffix at each endpoint contains all shorter matches.
            covered += min(run, end - last_end)
            last_end = end
    return longest, covered


@dataclass
class Counts:
    requests: int = 0
    long_echo_requests: int = 0
    input_length_sum: int = 0
    output_length_sum: int = 0
    covered_length_sum: int = 0
    longest_match: int = 0
    max_match_input_fraction: float = 0.0
    max_match_output_fraction: float = 0.0

    def add(self, n, m, longest, covered):
        self.requests += 1
        self.long_echo_requests += int(covered > 0)
        self.input_length_sum += n
        self.output_length_sum += m
        self.covered_length_sum += covered
        self.longest_match = max(self.longest_match, longest)
        self.max_match_input_fraction = max(self.max_match_input_fraction, longest / n)
        self.max_match_output_fraction = max(self.max_match_output_fraction, longest / m)

    def summary(self):
        return dict(**asdict(self), long_echo_request_fraction=self.long_echo_requests / self.requests,
                    covered_output_fraction=self.covered_length_sum / self.output_length_sum)


def audit(rows, min_span=16, public_only=False):
    total = Counts()
    by_source, by_id = defaultdict(Counts), defaultdict(Counts)
    identities, cache = {}, {}
    for row in rows:
        if row.get("role") in {"warmup", "boundary"}:
            continue
        if row.get("role") != "measure":
            raise ValueError("expected a bench measure, warmup or boundary row")
        benchmark, suite = row.get("benchmark"), row.get("suite")
        if benchmark is not None:
            if benchmark not in BENCHMARKS:
                raise ValueError("unknown benchmark")
            source = benchmark
        else:
            if suite not in SUITES:
                raise ValueError("missing or unknown benchmark or suite")
            if public_only:
                continue
            source = suite
        uid = row.get("id")
        if not isinstance(uid, str) or not (re.fullmatch("[0-9a-f]{20}", uid) or
                                          (source == "probe" and uid in {"probe-en", "probe-zh"})):
            raise ValueError("expected a project prompt ID or distribution probe ID")
        prompt, output = row.get("input_ids"), row.get("output_ids")
        for ids in (prompt, output):
            if not isinstance(ids, list) or not ids or any(type(t) is not int or not 0 <= t < 248320 for t in ids):
                raise ValueError("private raw.jsonl must contain valid input_ids and output_ids")
        fingerprint = token_hash(prompt)
        if (row.get("prompt_sha256", fingerprint) != fingerprint or
                row.get("input_tokens", len(prompt)) != len(prompt)):
            raise ValueError("input digest or length mismatch")
        key = source, fingerprint
        if identities.setdefault(uid, key) != key:
            raise ValueError("prompt ID maps to multiple sources or inputs")
        pair = fingerprint, token_hash(output)
        if pair not in cache:
            cache[pair] = overlap(prompt, output, min_span)
        for counter in (total, by_source[source], by_id[uid]):
            counter.add(len(prompt), len(output), *cache[pair])
    if not total.requests:
        raise ValueError("no matching measured requests")
    sources = {k: dict(**by_source[k].summary(), questions=0, long_echo_questions=0)
               for k in sorted(by_source)}
    for uid, counts in by_id.items():
        group = sources[identities[uid][0]]
        group["questions"] += 1
        group["long_echo_questions"] += int(counts.long_echo_requests > 0)
    return dict(min_span=min_span, public_only=public_only, questions=len(by_id),
                long_echo_questions=sum(c.long_echo_requests > 0 for c in by_id.values()),
                total=total.summary(), by_source=sources,
                by_id={k: dict(source=identities[k][0], **by_id[k].summary()) for k in sorted(by_id)})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("inputs", nargs="+", type=Path, help="private raw.jsonl files or run directories")
    p.add_argument("--min-span", type=int, default=16, help="minimum continuous token match for coverage")
    p.add_argument("--public-only", action="store_true", help="only prompts from the seven public benchmarks")
    p.add_argument("--out", type=Path, help="aggregate JSON destination (default stdout)")
    args = p.parse_args(argv)
    files = set()
    for path in args.inputs:
        paths = sorted(path.rglob("raw.jsonl")) if path.is_dir() else [path]
        if not paths:
            p.error("no raw.jsonl found in an input directory")
        for raw in paths:
            if not raw.is_file() or raw.resolve() in files:
                p.error("missing or duplicate input ledger")
            files.add(raw.resolve())
    if args.out and args.out.resolve() in files:
        p.error("output must be separate from input ledgers")
    result = audit((r for raw in sorted(files) for r in read_rows(raw)), args.min_span, args.public_only)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(args.out, result)
    else:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
