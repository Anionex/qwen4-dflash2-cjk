"""Recover launch geometry and GDN/normalization overlap from an Nsight Systems SQLite export."""
import argparse
import csv
import json
from pathlib import Path
import sqlite3
from statistics import mean


LAUNCH = """SELECT s.value, gridX, gridY, gridZ, blockX, blockY, blockZ, staticSharedMemory,
dynamicSharedMemory, count(*), sum(end-start), avg(end-start), min(end-start), max(end-start)
FROM CUPTI_ACTIVITY_KIND_KERNEL k LEFT JOIN StringIds s ON k.shortName=s.id
GROUP BY 1,2,3,4,5,6,7,8,9 ORDER BY 11 DESC"""
WINDOW = """SELECT k.start,k.end,k.streamId,n.value,k.gridX,k.gridY,k.gridZ
FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds n ON k.shortName=n.id ORDER BY k.start LIMIT 5000"""
PAIRS = {
    ("_causal_conv1d_update_kernel", "fused_sigmoid_gating_delta_rule_update_kernel", 4): "conv_gdn",
    ("fused_sigmoid_gating_delta_rule_update_kernel", "_layer_norm_fwd_1pass_kernel", 256): "gdn_norm",
    ("kernel_mha", "_fused_sigmoid_mul_kernel", 8): "qsa_gate",
}


def export(db, path, sql):
    rows = db.execute(sql)
    with path.open("w",newline="") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow([s[0] for s in rows.description])
        w.writerows(rows)


def overlap_rows(rows):
    """Use adjacent launches on the same stream. Exclude any idle gap from the tail."""
    prior, values = {}, {}
    for row in rows:
        stream, name = row["streamId"], row["value"]
        start, end = int(row["start"]), int(row["end"])
        if end < start:
            raise ValueError("negative kernel duration")
        if stream in prior:
            first, last, producer = prior[stream]
            if start < first:
                raise ValueError("kernel starts out of order")
            label = PAIRS.get((producer, name, int(row["gridX"])))
            if label:
                shared = max(0, min(end, last) - start)
                values.setdefault(label, []).append((end - start, shared, end - start - shared,
                                                     max(0, start - last)))
        prior[stream] = (start, end, name)
    if not values:
        raise ValueError("no recognized verification pairs in this window")
    fields = ("duration_us", "overlap_us", "tail_us", "idle_gap_us")
    return {label: dict(count=len(series), **{key: mean(v) / 1000
                                               for key, v in zip(fields, zip(*series))})
            for label, series in values.items()}


def overlap(path, all_pairs=False):
    with path.open(newline="", encoding="utf-8-sig") as f:
        table = overlap_rows(csv.DictReader(f))
    if all_pairs:
        return table
    if "gdn_norm" not in table:
        raise ValueError("no adjacent GDN and width-eight normalization kernels")
    norm = table["gdn_norm"]
    return dict(pairs=norm["count"], norm_us=norm["duration_us"], overlap_us=norm["overlap_us"],
                norm_outside_predecessor_us=norm["tail_us"])


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sqlite",type=Path,help="omit to analyze the existing window.csv")
    p.add_argument("--dir",type=Path,default=Path("evidence/engine/profile"))
    p.add_argument("--all-pairs", action="store_true", help="also report conv to GDN and QSA to gate")
    a=p.parse_args()
    if a.sqlite:
        a.dir.mkdir(parents=True,exist_ok=True)
        db=sqlite3.connect(a.sqlite.resolve().as_uri()+"?mode=ro",uri=True)
        export(db,a.dir/"launch.csv",LAUNCH)
        export(db,a.dir/"window.csv",WINDOW)
        db.close()
    print(json.dumps(overlap(a.dir/"window.csv", all_pairs=a.all_pairs),indent=2))
