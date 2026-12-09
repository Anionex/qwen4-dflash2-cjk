"""Seal the selected serving artifact, then assemble precommitted test inputs offline."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from common import LOCK, ROOT
from prompts_smoke import serialize

VERSION = "qwen4-dflash2-cjk/v1"
RANKING = "sha256-round-robin-v1"
VERIFIED = ROOT/"data/verified.json"
FOLLOWUP = ROOT/"data/independent-acceptance.json"
FOLLOWUP_SHA = "94f8ee7436496d9e0d8ed8afba83585f9ac5ca872436d8582165943385d36e73"
SOURCES = {"original": ("test", 100), "long": ("test_long", 20), "public": ("test_public", 80)}
LANGS = ("zh", "ja", "ko", "en", "code")
MODEL = "model.safetensors"
CONFIG = "config.json"
SEAL = "candidate.lock.json"


def canonical(obj):
    return (json.dumps(obj, sort_keys=True, ensure_ascii=False,
                       separators=(",", ":"), allow_nan=False) + "\n").encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def commitments(panel="initial"):
    require(panel in ("initial", "independent"), "unknown acceptance panel")
    if panel == "independent":
        require(sha(FOLLOWUP) == FOLLOWUP_SHA, "changed independent acceptance commitment")
        verified = json.loads(FOLLOWUP.read_bytes())
        require(verified["schema"] == "cjk-independent-acceptance/v1", "unknown commitment version")
    else:
        verified = json.loads(VERIFIED.read_bytes())
    require(verified["revision"] == LOCK["teacher"]["revision"], "different teacher revision")
    sources = {}
    for suite, (name, n) in SOURCES.items():
        spec = verified["splits"][name]
        require(spec["rows"] == n and set(spec["languages"]) == set(LANGS)
                and sum(spec["languages"].values()) == n
                and re.fullmatch("[0-9a-f]{64}", spec["sha256"]), f"invalid commitment for {name}")
        sources[suite] = {k: spec[k] for k in ("rows", "sha256", "languages", "scenarios")}
    return sources


def plans(options, sources):
    result = {"all": {name: "all" for name in SOURCES},
              **{name: {name: "all"} for name in SOURCES}}
    for item in options:
        label, sep, spec = item.partition("=")
        require(sep and re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]{0,31}", label)
                and label not in result, "invalid or repeated subset name")
        quotas = {}
        for part in spec.split(","):
            name, _, count = part.partition(":")
            require(name in SOURCES and name not in quotas, "invalid or repeated subset suite")
            if count != "all":
                require(count.isdecimal() and int(count) <= min(sources[name]["languages"].values()),
                        f"unavailable per-language quota for {name}")
                count = int(count)
            quotas[name] = count
        require(any(quotas.values()), "empty subset")
        result[label] = quotas
    return result


def evidence(candidate, selection, model_sha, config_sha, init, step):
    """Bind online validation or the selected train.py checkpoint to the frozen bytes."""
    blob = selection.read_bytes()
    report = json.loads(blob)
    require(isinstance(report, dict) and report.get("split", "validation") == "validation",
            "selection must come from validation")
    info = {"sha256": digest(blob), "split": "validation"}
    checkpoint = candidate.parent
    if re.fullmatch(r"step-\d+", checkpoint.name):
        require(int(checkpoint.name[5:]) == step, "selected checkpoint step mismatch")
    run, export = checkpoint.parent/"run.json", checkpoint/"roundtrip.json"
    if run.is_file():
        raw = run.read_bytes()
        training = json.loads(raw)
        identity = training["sha256"]
        require(identity.get("init", identity.get("base")) == init["sha256"]
                and step <= training["options"]["steps"], "training initialization or step mismatch")
        info["training_sha256"] = digest(raw)
    if export.is_file():
        raw = export.read_bytes()
        audit = json.loads(raw)
        require(audit["export_sha256"] == model_sha and audit["bitwise_equal"] is True
                and audit["config_differences"] == {}, "failed roundtrip evidence")
        info["roundtrip_sha256"] = digest(raw)
    recipe = checkpoint/"blend.json"
    if recipe.is_file():
        raw = recipe.read_bytes()
        blend = json.loads(raw)
        origin = blend["initialization"]
        require(blend["format"] == "qwen4-dflash2-cjk/blend-v1"
                and blend["teacher_revision"] == LOCK["teacher"]["revision"]
                and (origin["alias"], origin["revision"], origin["model_sha256"])
                == (init["alias"], init["revision"], init["sha256"])
                and blend["candidate_sha256"] == model_sha and blend["config_sha256"] == config_sha
                and blend["roundtrip_sha256"] == info.get("roundtrip_sha256") and blend["finite"] is True,
                "blend provenance mismatch")
        parts = []
        for side in ("left", "right"):
            parent, weight = blend[side], blend[side + "_weight"]
            count = parent.get("step", 0)
            require(type(count) is int and 0 <= weight <= 1
                    and re.fullmatch("[0-9a-f]{64}", parent["model_sha256"])
                    and ((parent == origin and count == 0) or (parent["kind"] == "checkpoint" and count > 0
                         and parent["inputs_sha256"]["init"] == init["sha256"])), "invalid blend endpoint")
            parts.append(dict(step=count, weight=weight, model_sha256=parent["model_sha256"]))
        require(sum(p["step"] for p in parts) == step
                and abs(sum(p["weight"] for p in parts) - 1) < 1e-12, "blend step or weight mismatch")
        info.update(blend_sha256=digest(raw), endpoints=parts, step_definition="sum of endpoint steps")
    if "metadata" in report:
        require(report.get("split") == "validation"
                and any(m.get("split") == "validation" and m.get("draft_sha256") == model_sha
                        and m.get("draft_config_sha256") == config_sha for m in report["metadata"].values()),
                "no matching serving artifact in online validation")
        info["kind"] = "online"
    elif "candidate_sha256" in report:
        require(report.get("split") == "validation" and report["candidate_sha256"] == model_sha
                and report.get("config_sha256") == config_sha, "selection digest mismatch")
        info["kind"] = "selection"
    else:
        require(selection.resolve() == (checkpoint/"validation.json").resolve()
                and run.is_file() and export.is_file() and report.get("pooled") and report.get("groups"),
                "expected train.py validation evidence beside the selected export")
        info["kind"] = "offline"
    return info


def publish(stage, out, marker):
    # Reserve a new directory exclusively. Install the completion record last.
    out.mkdir(mode=0o700)
    for path in list(stage.iterdir()):
        if path.name != marker:
            path.rename(out/path.name)
    (stage/marker).rename(out/marker)


def initialization(alias):
    require(alias in LOCK and alias != "teacher", "invalid initialization")
    origin = LOCK[alias]
    weights = [entry for name, entry in origin["files"].items() if Path(name).name == MODEL]
    require(len(weights) == 1 and "sha256" in weights[0], "ambiguous initialization")
    return dict(alias=alias, revision=origin["revision"], sha256=weights[0]["sha256"])


def seal(a):
    """Copy and seal the selected serving weights without accessing any test prompts."""
    require(a.step >= 1, "invalid step")
    init = initialization(a.init)
    revision = a.revision or subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "--verify", "HEAD"], text=True).strip()
    require(re.fullmatch("[0-9a-f]{40}", revision), "expected a full Git commit ID")
    panel = getattr(a, "panel", "initial")
    sources = commitments(panel)
    subsets = plans(a.subset, sources)
    if a.out.exists():
        raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.out.parent) as scratch:
        stage = Path(scratch)
        hashes = {}
        for name in (MODEL, CONFIG):
            source = a.candidate/name
            require(source.is_file() and source.stat().st_size, f"missing {name}")
            shutil.copyfile(source, stage/name)
            hashes[name] = sha(stage/name)
            require(hashes[name] == sha(source), f"changed during freeze: {name}")
            (stage/name).chmod(0o444)
        config = json.loads((stage/CONFIG).read_bytes())
        require(config.get("architectures") == ["DFlash2DraftModel"]
                and config.get("block_size") == 8, "expected an eight-slot DFlash2 serving export")
        model_sha, config_sha = hashes[MODEL], hashes[CONFIG]
        proof = evidence(a.candidate, a.selection, model_sha, config_sha, init, a.step)
        lock = dict(format=VERSION, candidate_sha256=model_sha, config_sha256=config_sha,
                    initialization=init, step=a.step, revision=revision,
                    frozen_at=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
                    validation_selection=proof, teacher_revision=LOCK["teacher"]["revision"],
                    models_sha256=digest(canonical(LOCK)), sources=sources,
                    ranking=RANKING, quotas=subsets, freeze_script_sha256=sha(__file__))
        if panel == "independent":
            lock.update(panel=panel, panel_sha256=FOLLOWUP_SHA)
        lock["seal_sha256"] = digest(canonical(lock))
        (stage/SEAL).write_bytes(canonical(lock))
        (stage/SEAL).chmod(0o444)
        publish(stage, a.out, SEAL)
    return {"candidate_sha256": model_sha, "config_sha256": config_sha,
            "frozen_at": lock["frozen_at"], "lock_sha256": sha(a.out/SEAL)}


def check_seal(lock):
    base = {k: v for k, v in lock.items() if k != "seal_sha256"}
    require(lock.get("format") == VERSION and lock.get("ranking") == RANKING
            and lock.get("seal_sha256") == digest(canonical(base)), "invalid candidate seal")
    panel = lock.get("panel", "initial")
    require(lock.get("panel_sha256") == (FOLLOWUP_SHA if panel == "independent" else None),
            "acceptance panel digest mismatch")
    require(lock["sources"] == commitments(panel) and lock["teacher_revision"] == LOCK["teacher"]["revision"]
            and lock["models_sha256"] == digest(canonical(LOCK)), "source or model commitments changed")
    selection = lock.get("validation_selection", {})
    require(selection.get("split") == "validation" and selection.get("kind") in ("online", "offline", "selection")
            and re.fullmatch("[0-9a-f]{64}", selection.get("sha256", ""))
            and all(re.fullmatch("[0-9a-f]{64}", lock.get(key, "")) for key in
                    ("candidate_sha256", "config_sha256", "freeze_script_sha256"))
            and re.fullmatch("[0-9a-f]{40}", lock.get("revision", ""))
            and type(lock.get("step")) is int and lock["step"] > 0
            and datetime.fromisoformat(lock.get("frozen_at", "")).utcoffset() == timedelta(hours=8),
            "incomplete v1 provenance")
    init = lock.get("initialization", {})
    require(init == initialization(init.get("alias")), "different initialization")
    quotas = lock.get("quotas", {})
    defaults = plans([], lock["sources"])
    options = [key+"="+",".join(f"{s}:{n}" for s, n in q.items())
               for key, q in quotas.items() if key not in defaults]
    require(quotas == plans(options, lock["sources"]), "invalid subset commitments")


def read_seal(candidate, expected=None):
    raw = (candidate/SEAL).read_bytes()
    lock = json.loads(raw)
    require(raw == canonical(lock) and (expected is None or digest(raw) == expected), "lock bytes changed")
    check_seal(lock)
    require(sha(candidate/MODEL) == lock["candidate_sha256"]
            and sha(candidate/CONFIG) == lock["config_sha256"], "frozen weights or config changed")
    return lock


def read_source(directory, suite, spec):
    path = directory/(SOURCES[suite][0]+".jsonl")
    require(not path.is_symlink() and path.is_file(), f"missing or linked source: {suite}")
    raw = path.read_bytes()
    require(digest(raw) == spec["sha256"], f"sealed input hash mismatch: {suite}")
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    require(serialize(rows) == raw, f"unexpected source serialization: {suite}")
    require(len(rows) == spec["rows"] and Counter(r["lang"] for r in rows) == spec["languages"]
            and Counter(r["scenario"] for r in rows) == spec["scenarios"], f"wrong strata: {suite}")
    for r in rows:
        require(r["id"] == digest(r["prompt"].encode())[:20] and "suite" not in r,
                f"invalid prompt ID or suite: {suite}")
        require(bool(r.get("benchmark")) == (suite == "public"), "invalid public benchmark label")
        if suite == "long":
            require(r.get("bucket") in ("medium", "long"), "unexpected long-context bucket")
        r["suite"] = suite
    return rows


def rank(text):
    return digest((RANKING + "/" + text).encode())


def stratified(rows, quotas):
    """Choose a balanced set deterministically, then retain the committed file order."""
    chosen = set()
    for suite, quota in quotas.items():
        for index, lang in enumerate(LANGS):
            groups = defaultdict(list)
            for row in rows:
                if row["suite"] == suite and row["lang"] == lang:
                    key = {"original": "scenario", "long": "bucket", "public": "benchmark"}[suite]
                    groups[row[key]].append(row["id"])
            buckets = [sorted(groups[key], key=rank) for key in sorted(groups, key=rank)]
            # Rotate the first group across languages so an odd quota covers both long buckets.
            first = index % len(buckets)
            buckets = buckets[first:] + buckets[:first]
            order = [b[i] for i in range(max(map(len, buckets), default=0)) for b in buckets if i < len(b)]
            n = len(order) if quota == "all" else quota
            require(0 <= n <= len(order), f"not enough {suite} rows for {lang}")
            chosen.update(order[:n])
    return [r["id"] for r in rows if r["id"] in chosen]


def id_bytes(ids):
    return ("\n".join(ids) + "\n").encode()


def assemble(a):
    """Open the three specified sealed sources only after the candidate checks pass."""
    # Verify the bytes to be served and the pre-declared split hashes before opening any tests.
    lock = read_seal(a.candidate, a.lock_sha256)
    if a.out.exists():
        raise FileExistsError(a.out)
    rows = []
    for suite in SOURCES:
        directory = a.public_sealed_dir if suite == "public" and a.public_sealed_dir else a.sealed_dir
        rows.extend(read_source(directory, suite, lock["sources"][suite]))
    require(len({r["id"] for r in rows}) == len(rows), "duplicate test prompt")
    combined = serialize(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.out.parent) as scratch:
        stage = Path(scratch)
        (stage/"test.jsonl").write_bytes(combined)
        (stage/"ids").mkdir()
        sets = {}
        for name, quotas in lock["quotas"].items():
            chosen = stratified(rows, quotas)
            raw = id_bytes(chosen)
            (stage/"ids"/(name+".txt")).write_bytes(raw)
            sets[name] = dict(rows=len(chosen), ids_sha256=digest(raw))
        final = dict(**lock, lock_sha256=digest(canonical(lock)), test_sha256=digest(combined),
                     test_rows=len(rows), subsets=sets)
        final["freeze_sha256"] = digest(canonical(final))
        (stage/"freeze.json").write_bytes(canonical(final))
        for file in stage.rglob("*"):
            if file.is_file():
                file.chmod(0o444 if file.name == "freeze.json" else 0o400)
        publish(stage, a.out, "freeze.json")
    return {"test_sha256": final["test_sha256"], "test_rows": len(rows),
            "subsets": {k: v["rows"] for k,v in sets.items()}}


def verify_manifest(final, prompts, ids=None, sample_ids=None):
    """Called independently before each test engine starts, including the AR baseline."""
    proof = {k: v for k, v in final.items() if k != "freeze_sha256"}
    require(final.get("freeze_sha256") == digest(canonical(proof)), "invalid final freeze digest")
    lock = {k: v for k, v in proof.items() if k not in ("lock_sha256", "test_rows", "test_sha256", "subsets")}
    check_seal(lock)
    require(digest(canonical(lock)) == final["lock_sha256"], "candidate lock mismatch")
    raw = prompts.read_bytes()
    require(digest(raw) == final["test_sha256"], "sealed test bytes changed")
    rows = [json.loads(line) for line in raw.splitlines()]
    require(len(rows) == final["test_rows"] == sum(n for _, n in SOURCES.values())
            and len({r["id"] for r in rows}) == len(rows), "wrong test count or duplicate prompts")
    # Remove only the added label. Each original byte stream must be recoverable without
    # access to the private source directory, even on an independent baseline machine.
    start = 0
    for suite, (_, n) in SOURCES.items():
        block = rows[start:start+n]
        original = [{k: v for k, v in r.items() if k != "suite"} for r in block]
        require(all(r.get("suite") == suite for r in block)
                and digest(serialize(original)) == lock["sources"][suite]["sha256"],
                f"combined test does not reproduce {suite}")
        start += n
    require(final["subsets"].keys() == lock["quotas"].keys(), "unexpected subset names")
    allowed = {}
    for name, quotas in lock["quotas"].items():
        selected = stratified(rows, quotas)
        checksum = digest(id_bytes(selected))
        require(final["subsets"][name] == dict(rows=len(selected), ids_sha256=checksum),
                "subset differs from precommitment")
        allowed[checksum] = set(selected)
    scope = {r["id"] for r in rows}
    for value in (ids, sample_ids):
        if value is not None:
            checksum = sha(Path(value[1:])) if value.startswith("@") else None
            require(checksum in allowed, "sealed runs require a precommitted @ids file")
            require(allowed[checksum] <= scope, "sampling IDs must be a subset of the selected prompts")
            scope = allowed[checksum]
    return lock


def verify(a):
    """Verify a transferred bundle without reopening any source test files."""
    lock = read_seal(a.candidate, a.lock_sha256)
    final = json.loads((a.test_dir/"freeze.json").read_bytes())
    require(verify_manifest(final, a.test_dir/"test.jsonl") == lock, "different candidate")
    for name, spec in final["subsets"].items():
        require(sha(a.test_dir/"ids"/(name+".txt")) == spec["ids_sha256"], "ID file changed")
    return dict(verified=True, candidate_sha256=lock["candidate_sha256"], test_sha256=final["test_sha256"])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True)
    for name, fn in (("seal", seal), ("assemble", assemble), ("verify", verify)):
        cmd = sub.add_parser(name, help=fn.__doc__)
        cmd.set_defaults(fn=fn)
        cmd.add_argument("--candidate", type=Path, required=True)
        if name != "verify":
            cmd.add_argument("--out", type=Path, required=True, help="New directory, never overwritten")
        if name == "seal":
            cmd.add_argument("--panel", choices=("initial", "independent"), default="initial",
                             help="Use independent for a new candidate after the earlier evaluation opened")
            cmd.add_argument("--init", required=True, help="Initial draft alias from models.lock.json")
            cmd.add_argument("--step", type=int, required=True)
            cmd.add_argument("--selection", type=Path, required=True)
            cmd.add_argument("--revision", help="Full Git commit ID, defaults to the checkout HEAD")
            cmd.add_argument("--subset", action="append", default=[], metavar="NAME=SUITE:N,...",
                             help="Precommit a per-language quota, e.g. fast=public:all,original:4,long:2")
        else:
            cmd.add_argument("--lock-sha256", help="Check the candidate.lock.json receipt from seal")
            if name == "assemble":
                cmd.add_argument("--sealed-dir", type=Path, required=True)
                cmd.add_argument("--public-sealed-dir", type=Path)
            else:
                cmd.add_argument("--test-dir", type=Path, required=True)
    args = p.parse_args(argv)
    result = args.fn(args)
    print(json.dumps(result, sort_keys=True))
    return result


if __name__ == "__main__":
    main()
