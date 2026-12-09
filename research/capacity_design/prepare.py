"""Prepare a diagnostic design from the archived CPU tables. No model code runs."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import NormalDist
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "distill_audit"))
from analyze import OUT, R, S, bank, load, read, sha, vp, weight
from credit import exposure

DEST = OUT.parent / "capacity-design"
LEVELS = ("17-32", "33-128", "129+")
SEED = "q4-cjk-capacity-v1"


def keyed(*args):
    value = json.dumps([SEED, *args], separators=(",", ":")).encode()
    return sha256(value).hexdigest()


def training_design():
    rows, m = load("credit", "init")
    x, _ = exposure(rows, m)
    ids = np.repeat([r[0] for r in rows], [r[3] for r in rows])
    difficult = (x["zh"] & x["first"] & x["teacher_new"] & x["teacher_han"]
                 & (m["pmax"] >= .90) & (m["covered"] == 0))
    eligible = (x["zh"] & ~x["synth"] & x["first"] & x["teacher_new"] & x["teacher_han"]
                & (m["pmax"] >= .90) & (m["target"] == m["sampled"]))
    pool = defaultdict(lambda: defaultdict(dict))
    for j in np.flatnonzero(eligible):
        ident, off = str(ids[j]), int(m["offset"][j])
        rank = int(m["rank"][j])
        if not m["covered"][j]:
            if m["cut"][j] >= 0 or rank <= 16:
                continue  # skip boundary ties
            kind = LEVELS[0 if rank <= 32 else 1 if rank <= 128 else 2]
        else:
            kind = "correct" if m["hit"][j] else "inside_miss"
        pool[ident][kind].setdefault(off, int(j))
    groups = {lev: {i for i, g in pool.items()
                    if "correct" in g and "inside_miss" in g and lev in g} for lev in LEVELS}
    candidates = set.union(*groups.values())
    assigned = set()
    ledger = bank("C")
    replay = bank("replay")
    triples = []
    for n in range(96):
        for lev in LEVELS:
            # Prefer prompts eligible for only one difficulty band to preserve balance.
            ident = min(groups[lev] - assigned, key=lambda i: (
                sum(i in g for g in groups.values()), keyed("prompt", lev, i)))
            assigned.add(ident)
            g = pool[ident]
            triple = {}
            for kind in (lev, "inside_miss", "correct"):
                off = min(g[kind], key=lambda a: keyed("anchor", ident, kind, a))
                j = g[kind][off]
                assert replay[ident]["output_ids"][off+1] == m["target"][j]
                triple["outside" if kind == lev else kind] = {
                    "offset": off, "target": int(m["target"][j]), "rank": int(m["rank"][j]),
                    "confidence": float(m["pmax"][j]), "gap_to_16": float(m["cut"][j])}
            triples.append(dict(id=ident, band=lev, data_hash=ledger[ident]["input_sha256"],
                                source=replay[ident]["source"], scene=ledger[ident]["scenario"],
                                anchors=triple))
    # Once matching has finished, randomize train/dev membership within each band.
    sets = {"micro_fit": [], "micro_dev": []}
    buckets = {lev: sorted([t for t in triples if t["band"] == lev],
                            key=lambda t: keyed("split", t["id"])) for lev in LEVELS}
    for j in range(96):
        for lev in LEVELS:
            sets["micro_fit" if j < 64 else "micro_dev"].append(buckets[lev][j])
    assert len(assigned) == len({tuple(replay[i]["prompt_ids"]) for i in assigned}) == 288
    assert not assigned.intersection(bank("val"))
    for size in [12, 48, 192]:
        freq = Counter(t["band"] for t in sets["micro_fit"][:size])
        assert all(freq[lev] == size // 3 for lev in LEVELS)
    info = dict(archive_hard_visits=int(difficult.sum()),
                valid_unique_outside=sum(len(g.get(lev, {})) for g in pool.values() for lev in LEVELS),
                matched_prompts=len(candidates), matched_by_band={k:len(g) for k,g in groups.items()},
                selected={k:dict(prompts=len(v), anchors=3*len(v),
                            bands=Counter(t["band"] for t in v),
                            source=Counter(t["source"] for t in v)) for k,v in sets.items()})
    return sets, info


def pilot():
    _, pos, _, _, meta = R.read_bank(OUT.parent/"cross-v1", "main01", R.vocabulary(), True)
    pts = [p for p in pos if p["lang"] == "zh" and p["slot"] == 1 and p["scenario"] != "copy"
           and p["kind"] == "novel" and "uniform_covered" in p]
    cells = np.array([p["input_lang"]+"-"+p["scenario"] for p in pts])
    scenes, sx = np.unique([p["scene"] for p in pts], return_inverse=True)
    _, cx = np.unique(cells, return_inverse=True)
    n = len(scenes)
    high = np.array([p["pmax"] >= .90 for p in pts])
    traces = {}
    for arm in ("init", "kl", "ce"):
        d = read(OUT/f"walk-{arm}.json")
        assert d["recipe"] == meta["recipe"] and d["sha256"] == weight(arm)
        assert vp.digest(d["rows"]) == d["rows_sha256"]
        data = {r["id"]:bytes.fromhex(r["masks"]) for r in d["rows"]}
        traces[arm] = np.array([[data[p["id"]][3*(p["j"]-1)+j]&1 for p in pts]
                                for j in (0,2)], dtype=float)
    assert np.array_equal(traces["init"][1], [p["uniform_covered"] for p in pts])
    miss = high & (traces["init"][1] == 0)
    boot = np.random.default_rng(20261209).multinomial(n, np.full(n,1/n),size=10000)
    normal = NormalDist()
    factor = normal.inv_cdf(1-.05/4) + normal.inv_cdf(.80)
    def measure(diff, select, balanced):
        width = 4 if balanced else 1
        totals = np.zeros((n,width,2))
        np.add.at(totals, (sx[select], cx[select] if balanced else np.zeros(select.sum(),int)),
                  np.column_stack((diff[select], np.ones(select.sum()))))
        draws = (boot @ totals.reshape(n,-1)).reshape(len(boot),width,2)
        assert np.all(draws[:,:,1] > 0)
        rates = (draws[:,:,0]/draws[:,:,1]).mean(axis=1)
        se = float(np.std(rates, ddof=1))
        return dict(pilot_se_pp=100*se, rough_mde_pp=100*factor*se,
                    different=int((diff[select] != 0).sum()))
    results = {}
    for baseline in ("init", "ce"):
        diff = traces["kl"]-traces[baseline]
        results["kl_vs_"+baseline] = {
            "high_novel_coverage_balanced":measure(diff[1],high,True),
            "novel_hit_balanced":measure(diff[0],np.ones(len(pts),bool),True),
            "high_out_recovery_pooled":measure(diff[1],miss,False)}
    return dict(scenes=n, novel=len(pts), high=int(high.sum()), baseline_out=int(miss.sum()),
                by_cell=Counter(str(x) for x in cells[miss]),
                by_cell_high=Counter(str(x) for x in cells[high]),
                assumptions="10k paired whole-scene draws. 80% power, two pairwise tests at two-sided alpha .025 each. Historical contrast, no seed variation.",
                sensitivity=results)


if __name__ == "__main__":
    assert sha(OUT/"raw.sha256") == "d8283e28b9ab873aaabf8593f4cd476bd08af1ecf9fa6bfa111cca25e945cff4"
    for row in (OUT/"raw.sha256").read_text().splitlines():
        digest, name = row.split("  ")
        assert sha(OUT/name) == digest
    plan = read(OUT/"plan.json")
    for k in ("C", "val", "replay"):
        assert sha(S/f"indices/{k}.jsonl") == plan["index"][k]
    assert sha(S/"kl/C/schedule.json") == plan["schedule"]
    sets, info = training_design()
    DEST.mkdir(parents=True, exist_ok=True)
    ledger = DEST/"micro.json"
    ledger.write_text(json.dumps(sets, indent=2, sort_keys=True)+"\n")
    summary = dict(ledger_sha256=sha(ledger), program_sha256=sha(Path(__file__)),
                   training=info, pilot=pilot())
    (DEST/"feasibility.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
    print(json.dumps(summary,indent=2))
