"""Join a dynamic target trace to SGLang request counters and recheck the physical row budget."""
import argparse
from collections import Counter, defaultdict
from itertools import permutations
import json
import math
from pathlib import Path

from dynamic_verify import choose


SHAPES = ("input_rows", "position_rows", "kv_rows", "draft_token_num",
          "request_width", "logit_rows", "hidden_rows")
SETTINGS = ("mode", "policy", "threshold", "sync", "overlap")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def audit_request(meta, trace_rows):
    """Validate one request, counting even an unconsumed launch under overlap."""
    rows = list(trace_rows)
    n, checks = meta["completion_tokens"], meta.get("spec_verify_ct", 0)
    if not checks:
        require(not rows and n == 1, "expected a prefill-only request")
        return dict(verify=0, launched=0, teacher_rows=0, settled_rows=0, switches=0,
                    short=0, wide=0, extra_rows=0, graph_launches=0, nominal_proposals=0,
                    verified_proposals=0, truncated_tail=0, confidence_fallbacks=0)
    require(type(checks) is int and 0 < checks < n and rows, "missing physical verification trace")
    settings = tuple(rows[0][k] for k in SETTINGS)
    mode, policy, threshold, sync, overlap = settings
    require(mode in ("dual", "hybrid") and sync in ("current", "lagged")
            and type(overlap) is bool, "bad verification configuration")
    require(checks <= len(rows) <= checks + int(overlap), "trace and settled verify counts disagree")
    totals = {0: 0}
    widths = []
    graphs = fallbacks = seen = 0
    for i, row in enumerate(rows):
        require(row["rid"] == meta["id"] and row["step"] == i + 1
                and tuple(row[k] for k in SETTINGS) == settings, "request, order or settings changed")
        w, done, total = row["width"], row["completed"], row["correct_total"]
        require(w in (4, 8) and all(row[k] == w for k in SHAPES), "physical row count changed")
        require(row["graph_width"] == w or mode == "hybrid" and row["graph_width"] is None,
                "wrong target graph")
        graphs += int(row["graph_width"] is not None)
        require(type(done) is int and type(total) is int and 0 <= i - done <= int(overlap)
                and seen <= done <= seen + 1 and done <= checks
                and totals.setdefault(done, total) == total, "inconsistent completed prefix")
        seen = done
        prev = None if not done else total - totals[done - 1]
        require(row["previous"] == prev and (not done or 0 <= prev < widths[done-1]),
                "previous acceptance out of bounds")
        mass, source = row["confidence"], row["confidence_step"]
        if policy == "confidence":
            if mass is None:
                require(sync == "lagged" and source is None, "missing current confidence")
                fallbacks += 1
            else:
                require(0 < source == i + 1 - int(sync == "lagged"), "confidence from the wrong block")
        else:
            require(mass is None and source is None, "unexpected confidence")
        require(w == choose(policy, threshold, i, prev, mass), "policy selected a different width")
        widths.append(w)

    good, nominal = meta["spec_num_correct_drafts"], meta["spec_num_proposed_drafts"]
    cap_hist, hist = meta["spec_cap_lens_histogram"], meta["spec_correct_drafts_histogram"]
    settled = widths[:checks]
    require(type(good) is int and nominal == checks * 7 and totals.setdefault(checks, good) == good,
            "bad nominal proposals or accepted count")
    require(all(type(x) is int and x >= 0 for x in [*cap_hist, *hist])
            and len(hist) <= 8 and len(cap_hist) <= 9 and sum(hist) == checks
            and sum(i * x for i, x in enumerate(hist)) == good
            and Counter(settled) == Counter({i: x for i, x in enumerate(cap_hist) if x}),
            "verification or acceptance histogram disagrees")
    require(math.isclose(meta["spec_cap_length"], sum(settled)/checks, rel_tol=1e-6)
            and math.isclose(meta["spec_accept_length"], n/checks, rel_tol=1e-6)
            and math.isclose(meta["spec_accept_rate"], good/nominal, rel_tol=1e-6),
            "inconsistent reported ratios")
    tail = 1 + checks + good - n
    require(0 <= tail < settled[-1], "illegal output-tail truncation")
    # With overlap there may be two final accepts whose individual values
    # have not reached the host at the time the final teacher pass launches.
    known = [totals[k] - totals[k-1] for k in range(1, seen+1)]
    remaining = Counter(dict(enumerate(hist)))
    remaining.subtract(known)
    require(all(v >= 0 for v in remaining.values()) and 0 <= checks-seen <= 2,
            "accepted histogram cannot match the trace")
    missing = list(remaining.elements())
    require(len(missing) == checks-seen and any(
        all(0 <= v < width for v, width in zip(order, settled[seen:]))
        and (order[-1] if order else known[-1]) >= tail
        for order in permutations(missing)), "no legal last-block acceptance")
    return dict(verify=checks, launched=len(rows), teacher_rows=sum(widths), settled_rows=sum(settled),
                switches=sum(a != b for a, b in zip(settled, settled[1:])),
                short=widths.count(4), wide=widths.count(8), extra_rows=sum(widths[checks:]),
                graph_launches=graphs, nominal_proposals=nominal, verified_proposals=sum(settled)-checks,
                truncated_tail=tail, confidence_fallbacks=fallbacks)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trace", type=Path, required=True)
    p.add_argument("--raw", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    from common import read_rows, atomic_json
    from bench import check_counts
    trace = defaultdict(list)
    for row in read_rows(a.trace):
        trace[row["rid"]].append(row)
    records, used = [], set()
    counts, warmups = Counter(), Counter()
    for file in a.raw:
        for request in read_rows(file):
            meta = request["meta"]
            rid = meta["id"]
            require(rid not in used, "duplicate request ID")
            used.add(rid)
            check_counts(request, 8)
            audit = audit_request(meta, trace.pop(rid, []))
            role = request["role"]
            require(role in ("measure", "warmup", "boundary"), "unknown benchmark role")
            records.append(dict(rid=rid, role=role, id=request["id"], trial=request["trial"], **audit))
            (counts if role == "measure" else warmups).update(audit)
    require(records and counts["launched"], "empty verification ledger")
    result = dict(requests=sum(r["role"] == "measure" for r in records), counts=dict(counts),
                  checked_warmup_and_boundary=dict(warmups), records=records,
                  other_trace_requests=len(trace), other_trace_rows=sum(r["width"] for v in trace.values() for r in v))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(a.out, result)
    print(json.dumps({k: v for k, v in result.items() if k != "records"}))


if __name__ == "__main__":
    main()
