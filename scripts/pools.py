"""Prepare generation inputs, union matching replays and index the verified bank."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import tempfile

from common import LOCK, ROOT, TAPS, atomic_json, read_rows, token_hash


def checked_data(root, split):
    allowed = {"train", "train_medium", "train_long", "validation", "validation_long",
               "validation_public", "smoke"}
    if split not in allowed:
        raise ValueError("only training, smoke and validation pools are accessible")
    spec = json.loads((ROOT/"data/verified.json").read_text())["splits"][split]
    file = root/(split+".jsonl")
    with file.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != spec["sha256"]:
            raise ValueError("prompt pool revision changed: "+split)
    return list(read_rows(file))


def write(path, rows):
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"empty or repeated record in {path}")
    path.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.NamedTemporaryFile("w",dir=path.parent,encoding="utf-8",delete=False) as f:
        for row in rows:
            print(json.dumps(row,ensure_ascii=False,separators=(",",":")),file=f)
        temp = Path(f.name)
    temp.replace(path)


def stats(rows):
    report = dict(rows=len(rows),by_language=Counter(r["lang"] for r in rows))
    if all("prompt_ids" in r and "output_ids" in r for r in rows):
        report.update(prompt_tokens=sum(len(r["prompt_ids"]) for r in rows),
                      supervised_tokens=sum(len(r["output_ids"]) for r in rows))
    return report


def prompts(a):
    # Keep the original train pool in a fixed order when extending a budget.
    exclude = {r["id"] for r in checked_data(a.data,"smoke")}
    seen = set()
    result = {}
    training = []
    for split,n in zip(("train","train_medium","train_long"),(a.short,a.medium,a.long)):
        if n < 0:
            raise ValueError("negative request count")
        if n == 0:
            continue
        rows = [r for r in checked_data(a.data,split) if r["id"] not in exclude][:n]
        if len(rows) != n or seen.intersection(r["id"] for r in rows):
            raise ValueError("insufficient or duplicate prompt IDs")
        seen.update(r["id"] for r in rows)
        write(a.out/(split+".jsonl"),rows)
        training.extend(rows)
        result[split]=stats(rows)
    val = []
    for source,name in (("validation_public","public"),("validation","original"),("validation_long","long")):
        for item in checked_data(a.data,source):
            if item["id"] in seen:
                raise ValueError("training/validation contamination")
            val.append({**item,"suite":name})
    write(a.out/"validation.jsonl",val)
    write(a.out/"training.jsonl",training)
    result["validation"]=stats(val)
    atomic_json(a.out/"pools.json",result)
    print(json.dumps(result))


def census(files):
    pools = {}
    for path in files:
        key, name = path.split("=",1)
        if key in pools:
            raise ValueError("duplicate named pool")
        pool = list(read_rows(Path(name)))
        if not pool or len({r["id"] for r in pool}) != len(pool):
            raise ValueError(f"{key} must be nonempty and unique")
        pools[key]=pool
    return pools


def reuse(a):
    """Seed a new study with the exact validation stream and optional matching training rows."""
    if a.source.resolve() == a.out.resolve():
        raise ValueError("use a different study for an extension")
    src, dst = a.source/"generated", a.out/"generated"
    recipe = json.loads((src/"recipe.json").read_bytes())
    signature = hashlib.sha256(json.dumps(recipe["fields"], sort_keys=True).encode()).hexdigest()
    if signature != recipe["sha256"] or recipe["fields"]["teacher"] != LOCK["teacher"]["revision"]:
        raise ValueError("unrecognized generation recipe")
    dst.mkdir(parents=True, exist_ok=True)
    manifest = dst/"recipe.json"
    if manifest.exists() and json.loads(manifest.read_bytes()) != recipe:
        raise ValueError("different generation recipe in destination")
    streams = [("validation", "validation")]
    if a.training:
        streams.append(("training", "raw"))
    summary = {"recipe": signature}
    for prompts_name, raw_name in streams:
        prompts = list(read_rows(a.out/"prompts"/(prompts_name+".jsonl")))
        permitted = {r["id"]: r for r in prompts}
        raw = raw_name + ".jsonl"
        selected = [row for row in read_rows(src/raw) if row["id"] in permitted]
        keys = {r["id"] for r in selected}
        if (len(selected) != len(keys) or len(permitted) != len(prompts)
                or (raw_name == "validation" and keys != permitted.keys())):
            raise ValueError("incomplete validation or duplicate source IDs")
        for row in selected:
            if (row["teacher_revision"] != LOCK["teacher"]["revision"]
                    or any(row.get(k) != v for k, v in permitted[row["id"]].items())):
                raise ValueError("different source row " + row["id"])
        path = dst/raw
        if path.exists():
            # A resumed generation may already contain additional rows.
            existing = list(read_rows(path))
            previous = {r["id"]: r for r in existing}
            if (len(previous) != len(existing) or previous.keys() - permitted.keys()
                    or any(previous.get(r["id"]) != r for r in selected)):
                raise ValueError("inconsistent generated stream in destination")
        elif selected:
            write(path, selected)
        summary[raw_name] = stats(selected)
    atomic_json(manifest, recipe)
    atomic_json(a.out/"reused.json", summary)
    print(json.dumps(summary))


def combine(pools):
    ids,seqs,roles = {},{},{}
    for key,pool in pools.items():
        for r in pool:
            if r["teacher_revision"]!=LOCK["teacher"]["revision"]:
                raise ValueError("different teacher for "+r["id"])
            if len(r["output_ids"])<2:
                raise ValueError("no usable teacher continuation for "+r["id"])
            stream=token_hash(r["prompt_ids"]+r["output_ids"])
            ident=r["id"]
            if (ident in ids and ids[ident] != r) or seqs.get(stream,ident)!=ident:
                raise ValueError("conflicting or duplicate replay stream")
            if ident in roles and (key=="val")!=(roles[ident]=="val"):
                raise ValueError("validation record would leak into training")
            seqs[stream],ids[ident],roles[ident]=ident,r,key
    return list(ids.values())


def prepare(a):
    pools=census(a.pool)
    combined=combine(pools)
    a.out.mkdir(parents=True,exist_ok=True)
    write(a.out/"replay.jsonl",combined)
    lock={k:dict(ids=[r["id"] for r in rows],**stats(rows)) for k,rows in pools.items()}
    atomic_json(a.out/"pools.json",lock)
    print("unique complete replays",stats(combined),flush=True)


def partition(a):
    from teacher import check_file
    root=a.bank/"taps"
    params=json.loads((a.bank/"recipe.json").read_text())
    expected=hashlib.sha256(json.dumps(params["fields"],sort_keys=True).encode()).hexdigest()
    if expected!=params["sha256"] or params["fields"]["teacher"]!=LOCK["teacher"]["revision"]:
        raise ValueError("invalid recipe digest or teacher")
    if params["fields"]["tap_ids"]!=list(TAPS):
        raise ValueError("unexpected teacher feature layers")
    original={r["id"]:r for r in read_rows(a.bank/"features.jsonl")}
    checked={}
    for r in read_rows(a.out/"replay.jsonl"):
        item=check_file(root,r)
        if original.get(item["id"])!=item:
            raise ValueError("feature index mismatch for "+item["id"])
        paths={k:os.path.relpath(a.bank/item[k],a.out) for k in ("path","head_path") if k in item}
        checked[item["id"]]={**item,**paths}
    for name,spec in json.loads((a.out/"pools.json").read_text()).items():
        rows=[checked[k] for k in spec["ids"]]
        if sum(r["assistant_tokens"] for r in rows)!=spec["supervised_tokens"]:
            raise ValueError("changed supervision")
        write(a.out/(name+".jsonl"),rows)
        print(name,len(rows),spec["supervised_tokens"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(required=True)
    for name,fn in [("prompts",prompts),("reuse",reuse),("prepare",prepare),("partition",partition)]:
        child=sub.add_parser(name)
        child.set_defaults(fn=fn)
        child.add_argument("--out",type=Path,required=True)
        if name=="prompts":
            child.add_argument("--data",type=Path,default=ROOT/"data")
            child.add_argument("--short",type=int,default=800)
            child.add_argument("--medium",type=int,default=140)
            child.add_argument("--long",type=int,default=80)
        elif name=="reuse":
            child.add_argument("--source",type=Path,required=True)
            child.add_argument("--training",action="store_true")
        elif name=="prepare":
            child.add_argument("--pool",action="append",required=True,help="NAME=path/to/raw-or-selected.jsonl")
        else:
            child.add_argument("--bank",type=Path,required=True)
    a=p.parse_args()
    a.fn(a)
