"""Train from two verified live_soft captures using the original SpecForge update loop.

Default to a CPU ledger check. Explicitly enable --train for a new run, and
--recaptured when the teacher generated a different continuation. The original
protocol and recorded results are never overwritten.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from types import SimpleNamespace

from tiled_recipe import (DATA, HERE, ROOT, INVENTORY, FILES, anchor_coverage, archive,
                          bucket, encode, full_pass, read, sha)
from common import LOCK, TAPS, atomic_json, read_rows
from servers import server


def inspect(root, spec, recaptured):
    src = DATA / "tiled-sources.jsonl"
    assert sha(src.read_bytes()) == INVENTORY
    selected = {x["id"]: x for x in read_rows(src)}
    captures = read(DATA.parent / "continuation/capture-audit.json")["captures"]
    engine = server("incoai", None, ctx=32768, width=8, prefill=-1, draft_backend="flashinfer")
    records, recipes, changes = {}, {}, Counter()
    for name, _, alignment in FILES:
        folder = root / name
        meta, recipe = read(folder / "summary.json"), read(folder / "recipe.json")
        f = recipe["fields"]
        assert sha(json.dumps(f, sort_keys=True).encode()) == recipe["sha256"] == meta["recipe"]
        assert f["split"] == "train" and f["teacher"] == LOCK["teacher"]["revision"]
        expected = captures[name]
        assert f["engine"] == engine and f["draft_revision"] == LOCK["incoai"]["revision"]
        assert f["plan"] == [r[:2] for r in expected["ids_and_hashes"]]
        for k in ("sampling", "draft", "live_head", "prompts_sha256"):
            assert f[k] == expected["fields"][k], k
        for writer, fingerprint in f["writers"].items():
            # The later bench.run entry point only factored out main().
            assert fingerprint in {expected["fields"]["writers"][writer],
                                   sha((ROOT / "scripts" / writer).read_bytes())}
        assert set(f["writers"]) == set(expected["fields"]["writers"])
        assert f["draft"]["weights_sha256"] == LOCK["incoai"]["files"]["model.safetensors"]["sha256"]
        assert f["tap_ids"] == list(TAPS) and f["engine"]["chunked_prefill_size"] == -1
        assert f["live_head"]["head"]["bindings_sha256"] == spec["bank_receipt"]["bindings"]
        assert f["live_head"]["writer"] == sha((HERE / "live_soft.py").read_bytes())
        assert f["sampling"]["temperature"] == 0 and f["sampling"]["top_k"] == 1
        for k, h in meta["sha256"].items():
            assert sha((folder / (k + ".jsonl")).read_bytes()) == h
        if not recaptured:
            assert meta["sha256"]["aligned"] == alignment
        recipes[name] = meta["recipe"]
        decisions = {r["id"]: r for r in read_rows(folder / "qa.jsonl")}
        for d in read_rows(folder / "features.jsonl"):
            ident = d["id"]
            if ident not in selected:
                continue
            r, q = selected[ident], decisions[ident]
            assert name == r["capture"] and ident not in records
            assert q["prompt_sha256"] == r["prompt_sha256"] and d["lang"] == r["lang"] == q["lang"]
            assert q["kept"] == d["assistant_tokens"] and q["input_sha256"] == d["input_sha256"]
            assert d["prompt_tokens"] == r["prompt"] and d["recipe"] == meta["recipe"]
            assert d["tokens"] == r["prompt"] + q["kept"] and f["sampling"]["max_new_tokens"] == r["max_new_tokens"]
            if d["input_sha256"] != r["input_sha256"]:
                assert recaptured
                changes["different_rollout"] += 1
            if (q["response_lang"] != r["lang"] or d["assistant_tokens"] <= spec["width"]
                    or sum(s["offset"] + 1 < q["kept"] for s in q["steps"]) < 8
                    or set(q["signals"]) & {"short_cycle", "cycle_at_end", "repeated_span", "fffd_interior", "open_think"}
                    or bucket(d["tokens"]) != bucket(r["length"])):
                assert recaptured
                changes["ineligible"] += 1
                continue
            records[ident] = SimpleNamespace(id=ident, lang=r["lang"], length=d["tokens"],
                                            supervised=q["kept"], digest=d["input_sha256"])
    assert len({r.digest for r in records.values()}) == len(records)
    if not recaptured:
        assert set(records) == set(selected)
    return records, recipes, changes


def windows_for(records, template, spec):
    """Preserve the reference language and context of each visit on fresh captures."""
    pools = defaultdict(list)
    for k, r in sorted(records.items()):
        pools[r.lang, bucket(r.length)].append(k)
    updates, counts, replacements = [], Counter(), 0
    for block in template:
        row = [v["id"] if v["id"] in records else None for v in block]
        for j, d in enumerate(block):
            if row[j] is None:
                candidates = (k for k in pools[d["lang"], d["bucket"]] if k not in row)
                row[j] = min(candidates, key=lambda k: (counts[k], k))
                replacements += 1
            r = records[row[j]]
            assert r.lang == d["lang"] and bucket(r.length) == d["bucket"]
            counts[row[j]] += 1
        assert len(set(row)) == spec["batch"]
        updates.append(row)
    plan, coverage = full_pass.assign(updates, records, anchor_coverage.Coverage(spec["seed"]),
                                      spec["width"], bucket, spec["checkpoints"])
    return plan, coverage, replacements


def fit(root, out, plan, source, spec, receipt):
    import torch
    import experiment as e
    import windows
    from convert import draft_config, from_serving
    from safetensors.torch import load_file
    from train import fingerprint, save_candidate
    from train_data import index_records
    assert e.sha(e.BIND) == e.BIND_SHA and e.sha(e.BASE / "model.safetensors") == e.bench.locked_draft("incoai")[1]
    assert torch.cuda.is_available()
    verified = {}
    for name, _, _ in FILES:
        for r in index_records(root / name / "features.jsonl", draft_config(), soft=True, bindings_sha256=e.BIND_SHA):
            if r.id in source:
                expected = source[r.id]
                assert (r.ids_hash, r.length, r.supervised) == (expected.digest, expected.length, expected.supervised)
                assert r.id not in verified
                verified[r.id] = r
    assert verified.keys() == source.keys()
    out.mkdir(parents=True, exist_ok=False)
    protocol = dict(tag=out.name, reference=sha(encode(spec)), recipe=receipt, seed=spec["seed"],
                    width=spec["width"], batch=spec["batch"], lr=spec["lr"], checkpoints=spec["checkpoints"],
                    terms=spec["terms"], schedule={"sha256": receipt["schedule"]})
    atomic_json(out / "protocol.json", protocol)
    atomic_json(out / "schedule.json", plan)
    windows.run(SimpleNamespace(records=verified), out, "B", spec["terms"]["B"], plan, protocol)
    checkpoint = out / "B/step-9600.safetensors"
    final = read(out / "B/final.json")
    assert e.sha(checkpoint) == final["checkpoints"][-1]["sha256"]
    model = from_serving(e.BASE)
    start = fingerprint(model)
    model.load_state_dict(load_file(checkpoint), strict=True, assign=True)
    save_candidate(SimpleNamespace(base=e.BASE, out=out), 9600, model, None, start)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank", type=Path, default=Path("work/capacity-v1"))
    p.add_argument("--recaptured", action="store_true")
    p.add_argument("--train", action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if not __debug__ or (args.train and not args.out):
        p.error("use normal Python checks and supply a fresh --out for training")
    files = archive()
    spec = json.loads(files["protocol.json"])
    template = json.loads(files["schedule.json"])
    for name, digest in spec["code"].items():
        path = HERE / name if (HERE / name).is_file() else ROOT / "scripts" / name
        assert sha(path.read_bytes()) == digest, name
    source, recipes, changes = inspect(args.bank, spec, args.recaptured)
    plan, coverage, replaced = windows_for(source, template, spec)
    if not args.recaptured:
        assert not replaced and plan == template and coverage == spec["coverage"]
    receipt = dict(schedule=sha(encode(plan)), captures=recipes, recaptured=args.recaptured, changed=changes,
                   records=len(source), replaced_visits=replaced, unique_anchors=coverage["9600"]["total"],
                   valid_slots=sum(v["slots"] for block in plan for v in block), driver=sha(Path(__file__).read_bytes()))
    print(json.dumps(receipt), flush=True)
    if args.train:
        fit(args.bank, args.out, plan, source, spec, receipt)


if __name__ == "__main__":
    main()
