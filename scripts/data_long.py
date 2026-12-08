"""Generate local, deterministic long prompts. No external services or teacher calls."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import string

from common import LOCK, prompt_ids, token_hash, tokenizer
from prompts_long import TOPIC, VENUE, FORM, TASK, NOTE, SCENES
from prompts_smoke import row, serialize

LANG = ("zh", "ja", "ko", "en", "code")
BUCKETS = ("medium", "long")
RANGE = {"medium": (6144, 12288), "long": (18432, 26624)}
SPLITS = {"train": (0, 12), "validation": (12, 16), "test": (16, 20)}
LOCATIONS = {k: v.split("|" if "|" in v else " ") for k, v in VENUE.items()}
TOPICS = {k: v.split("|" if "|" in v else " ") for k, v in TOPIC.items()}
COMMENTS = {k: v.split("|") for k, v in NOTE.items()}
NONCE = "cjk-long-4"
GROUPS = {
    "train": "elm oak fir ash yew pine birch cedar beech maple".split(),
    "validation": "alpine echo mist lunar east cloud ice lake stone crest".split(),
    "test": "lyric torch rose hall reed solo brass choir jazz arch".split(),
}
CODE_TASKS = [
    "Compute the total delay relative to plan for each group, including early finishes as negative delays. Rank groups by average delay with stable alphabetical tie breaks.",
    "Filter records to the groups {keys}. Return, for each, the first observation whose actual value exceeds plan by at least 8. Return null when none qualifies.",
    "Find the longest contiguous run of observations whose actual value is below plan. Return both endpoint IDs, preferring the earliest run if lengths tie.",
    "Produce a per-group rolling mean of actual values over the five latest records of that group, including the current observation. Ignore incomplete windows.",
    "Find the highest absolute error per group along with every observation ID that attains it. Include an explicit test for tied maxima.",
    "Calculate each group's weighted average of actual values, using plan as the positive weight. Handle rows arriving in arbitrary group order.",
    "Build an index of batches by observatory. For each observatory, return the lower median of (measured minus expected) and every batch below that median, retaining file order.",
    "Read these observation logs and return a mapping from observatory to the number of times measured crosses from strictly below to at least expected. The previous measurement must come from the same observatory.",
    "Read the show ledger and report the first evening on which each stage's cumulative seats used reached 200. Return null if it never did. Use input order and handle repeated stage names.",
    "Aggregate offered and used seats by stage for this season. Return only stages with occupancy below 85 percent, ordered by exact occupancy and then stage name. Avoid rounding in the comparison.",
]


def document(rng, lang, split, form, uid):
    left, right = SPLITS[split]
    day = rng.randint(1, 90)
    h = rng.randrange(17, 21) if split == "test" else rng.randrange(8, 20)
    minutes = rng.randrange(4, 24) * 5
    planned = rng.randint(18, 157)
    actual = planned - rng.randint(0, planned // 2)
    if lang == "code":
        group = rng.choice(GROUPS[split])
        if split == "test":
            return f"{uid};{group};{planned};{actual}"
        actual = planned + rng.randint(-16, 28)
        if split == "validation":
            return f"batch={uid} observatory={group} expected={planned} measured={actual}"
        if form == 0:
            return f"{uid},{group},{planned},{actual}"
        if form == 1:
            return json.dumps(dict(id=uid, group=group, plan=planned, actual=actual), separators=(",", ":"))
        return f"{uid}\t{group}\t{planned}\t{actual}"
    return FORM[lang][form].format(
        uid=uid,
        day=day,
        h=h,
        minutes=minutes,
        p=planned,
        a=actual,
        topic=rng.choice(TOPICS[lang][left:right]),
        loc=rng.choice(LOCATIONS[lang][left:right]),
        note=rng.choice(COMMENTS[lang][left:right]),
    )


def question(lang, kind, form, focus, program):
    if lang != "code":
        return TASK[lang][kind].format(keys="、".join(focus) if lang in {"zh", "ja"} else ", ".join(focus))
    schema = (
        "CSV fields: id, group, plan, actual.",
        "JSON Lines with keys id, group, plan and actual.",
        "Tab-separated columns: id, group, plan, actual.",
        "Each line contains four space-separated key=value fields: batch, observatory, expected, measured.",
        "Semicolon-separated columns: evening ID, stage, seats offered, seats used.",
    )[form]
    task = CODE_TASKS[kind].format(keys=", ".join(focus))
    return (
        f"{schema} {task} Write a complete {program} program reading standard input, skipping blank lines, and emitting JSON. "
        "Do not copy the data into the program. Include a small self-test using a separate example. Return code only."
    )


def make(tok, split, bucket, n):
    lang = (LANG + ("zh",) * 5 if split == "train" else LANG)[n % (10 if split == "train" else 5)]
    seed = f"{NONCE}/{split}/{bucket}/{n}"
    rng = random.Random(seed)
    lower, upper = RANGE[bucket]
    target = rng.randrange(lower + 384, upper - 384)
    i = n // 10 if split == "train" else n // 5
    kind = (
        (i + n % 10 + int(bucket == "long")) % 6
        if split == "train"
        else ((6 if split == "validation" else 8) + (i + int(bucket == "long")) % 2)
    )
    form = rng.randrange(3) if split == "train" else (3 if split == "validation" else 4)
    program = rng.choice(["Python 3", "Python 3", "JavaScript (Node.js)", "Go"])
    prefix = {"train": "D", "validation": "N", "test": "S"}[split]
    stem = prefix + "".join(rng.choices(string.ascii_uppercase, k=3))
    docs, ids, observed = [], [], set()

    def render(count):
        while len(docs) < count:
            uid = f"{stem}-{len(docs) + 1:04d}"
            for _ in range(60):
                value = document(rng, lang, split, form, uid)
                content = value.replace(uid, "")
                if content not in observed:
                    observed.add(content)
                    break
            else:
                raise ValueError("record diversity exhausted")
            ids.append(uid)
            docs.append(value)
        # Ask for different non-contiguous regions, including evidence near both ends.
        pick = [ids[int(count * x)] for x in fractions]
        if lang == "code":
            pick = groups
        q = question(lang, kind, form, pick, program)
        return "\n".join(docs[:count]) + "\n\n" + q

    fractions = [rng.uniform(0.015, 0.13), rng.uniform(0.33, 0.58), rng.uniform(0.8, 0.97)]
    if n % 3:
        fractions.append(rng.uniform(0.61, 0.75))
    rng.shuffle(fractions)
    groups = rng.sample(GROUPS[split], 3)
    sample = render(20)
    body = "\n".join(docs) + "\n"
    overhead = len(tok.encode(sample[len(body) :], add_special_tokens=False)) + 24
    size = max(20, round((target - overhead) * 20 / len(tok.encode(body, add_special_tokens=False))))
    for _ in range(5):
        text = render(size)
        full = prompt_ids(tok, text)
        count = len(full)
        if lower <= count <= upper:
            break
        size = max(20, round(size * (target - overhead) / (count - overhead)))
    else:
        raise ValueError(f"cannot fit {seed}")
    if count + 512 > (16384 if bucket == "medium" else 32768):
        raise ValueError("no output headroom")
    obj = row(lang, "coding" if lang == "code" else SCENES[kind], text, "synthetic/" + split)
    obj.update(
        bucket=bucket,
        prompt_tokens=count,
        prompt_sha256=token_hash(full),
        records=size,
        recipe=f"{split}-{lang}-{form}-{kind}",
    )
    # Parsed content fingerprints exclude artificial document identifiers.
    # Document order does not affect duplicate checks.
    signatures = {
        hashlib.blake2s(doc.replace(uid, "").encode(), digest_size=12).digest()
        for uid, doc in zip(ids[:size], docs[:size])
    }
    return obj, signatures


def generate(assets, out, sealed, nmedium, nlong, workers):
    tok = tokenizer(assets)
    out.mkdir(exist_ok=True, parents=True)
    sealed.mkdir(exist_ok=True, parents=True, mode=0o700)
    all_ids = set()
    fingerprints = set()
    prior = []
    manifest = {
        "revision": LOCK["teacher"]["revision"],
        "seed": NONCE,
        "required_output_room": 512,
        "splits": {},
    }

    def build(plan):
        return make(tok, *plan)

    with ThreadPoolExecutor(workers) as executor:
        for split, buckets in [
            ("validation", [(b, 10) for b in BUCKETS]),
            ("test", [(b, 10) for b in BUCKETS]),
            ("train", [("medium", nmedium)]),
            ("train", [("long", nlong)]),
        ]:
            name = f"train_{buckets[0][0]}" if split == "train" else f"{split}_long"
            plans = [(split, b, n) for b, N in buckets for n in range(N)]
            rows = []
            for obj, sigs in executor.map(build, plans):
                if obj["id"] in all_ids or obj["prompt_sha256"] in fingerprints:
                    raise ValueError("duplicate prompt")
                # A shared record is tolerable only within a split. Reject overlapping banks.
                for other, earlier in prior:
                    if other != split and not sigs.isdisjoint(earlier):
                        raise ValueError("record leakage across splits")
                if len(sigs) != obj["records"]:
                    raise ValueError("repeated record content")
                if sigs:
                    for _, bank in prior:
                        if len(sigs & bank) >= 0.2 * min(len(sigs), len(bank)):
                            raise ValueError("near-duplicate long prompt")
                prior.append((split, sigs))
                all_ids.add(obj["id"])
                fingerprints.add(obj["prompt_sha256"])
                rows.append(obj)
                if len(rows) % 100 == 0:
                    print(name, len(rows), flush=True)
            data = serialize(rows)
            path = (sealed if split == "test" else out) / (name + ".jsonl")
            if path.exists() and path.read_bytes() != data:
                raise ValueError(f"refusing to replace an existing split: {path}")
            if not path.exists():
                tmp = path.with_suffix(".part")
                tmp.write_bytes(data)
                tmp.replace(path)
            if split == "test":
                path.chmod(0o400)
            lengths = [r["prompt_tokens"] for r in rows]
            details = dict(
                rows=len(rows),
                bytes=len(data),
                sha256=hashlib.sha256(data).hexdigest(),
                tokens=sum(lengths),
                min=min(lengths),
                max=max(lengths),
                by_bucket_language=Counter(r["bucket"] + "/" + r["lang"] for r in rows),
                scenarios=Counter(r["scenario"] for r in rows),
            )
            manifest["splits"][name] = details
            print(name, json.dumps(details), flush=True)
    manifest["unique_prompts"] = len(fingerprints)
    manifest["unique_documents"] = len(set().union(*(s for _, s in prior)))
    manifest["document_count"] = sum(len(s) for _, s in prior)
    (out / "long_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teacher", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path(".run/data/long-rebuilt"))
    p.add_argument("--sealed", type=Path, default=Path(".run/data/long-rebuilt/sealed"))
    p.add_argument("--medium", type=int, default=800)
    p.add_argument("--long", type=int, default=500)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    if min(a.medium, a.long) < 10 or a.medium % 10 or a.long % 10 or not 1 <= a.workers <= 8:
        p.error("training counts must be positive multiples of 10 and workers in 1..8")
    generate(a.teacher, a.out, a.sealed, a.medium, a.long, a.workers)
