"""Build original and licensed prompts from pinned training files. No teacher calls."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from data_audit import LANGS, read
from data_sources import ROOT, SOURCES, download, file_sha256
from prompts_filter import Dedup, eligible, scenario
from prompts_smoke import row, serialize, smoke

VAL_HASH = "0440fa6d06db10ca76b5ff8661bff03805849b4e8dade5539e2555d9eb787c83"
TEST_HASH = "ce05e08abb15e9d533096846f216737268b308302c2fd13eeadcf37e8bbcd90c"
FIELDS = {
    "aya": ["inputs", "language_code", "annotation_type"],
    "oasst": ["lang", "role", "text", "parent_id", "labels", "deleted", "review_result"],
    "open_code": ["input", "average_test_score"],
    "kovast": ["conversations"],
    "twllm": ["dataset", "conversations"],
}
CAPS = {
    "aya": dict(zh=1000, ja=1350, ko=150, en=450),
    "oasst": dict(zh=550, ja=150, ko=20, en=950),
    "open_code": dict(code=1450),
    "kovast": dict(ko=1400),
    "twllm": dict(zh=6900),
}


def prompt(source, x):
    if source == "aya":
        lang = {"zho": "zh", "eng": "en", "jpn": "ja", "kor": "ko"}.get(x["language_code"])
        if lang and x["annotation_type"] == "original-annotations":
            return lang, x["inputs"]
    if (
        source == "oasst"
        and x["parent_id"] is None
        and x["role"] == "prompter"
        and (x["lang"] in CAPS[source] and x["review_result"] and not x["deleted"])
    ):
        ratings = dict(zip(x["labels"]["name"], x["labels"]["value"]))
        if ratings.get("quality", 0) >= 0.5 and not any(
            ratings.get(label, 0)
            for label in (
                "spam",
                "lang_mismatch",
                "pii",
                "not_appropriate",
                "hate_speech",
                "sexual_content",
                "violence",
                "toxicity",
            )
        ):
            return x["lang"], x["text"]
    if source == "open_code" and x["average_test_score"] == 1.0:
        return "code", x["input"]
    if source == "kovast" and x["conversations"] and x["conversations"][0]["from"] == "user":
        return "ko", x["conversations"][0]["value"]
    if source == "twllm" and x["dataset"] == "twllm-synthetic" and x["conversations"][0]["role"] == "human":
        return "zh", x["conversations"][0]["content"]


def extract(source, path, converter, dedup, rejected):
    import pyarrow.parquet as pq

    accepted = Counter()
    snippets = Counter()
    i = -1
    f = pq.ParquetFile(path)
    for batch in f.iter_batches(batch_size=1024, columns=FIELDS[source]):
        for x in batch.to_pylist():
            i += 1
            content = prompt(source, x)
            if not content:
                continue
            lang, text = content
            if accepted[lang] >= CAPS[source][lang]:
                continue
            text = text.strip()
            if lang == "zh":
                text = converter.convert(text)
            if not eligible(lang, text):
                rejected["domain_or_language"] += 1
                continue
            if lang == "code":
                text = (
                    text
                    + "\nProvide a complete implementation. Return only source code, with tests as appropriate."
                )
            elif lang == "ja":
                if snippets[text[:10]] >= 8:
                    rejected["common_prefix"] += 1
                    continue
            elif lang == "zh" and snippets[text[:12]] >= 15:
                rejected["common_prefix"] += 1
                continue
            reason = dedup.add(text)
            if reason:
                rejected[reason] += 1
                continue
            snippets[text[: 10 if lang == "ja" else 12]] += 1
            accepted[lang] += 1
            yield dict(row(lang, scenario(lang, text), text, source), source_row=i)
            if all(accepted[lang] >= limit for lang, limit in CAPS[source].items()):
                return


def interleave(groups, weights):
    used = Counter()
    for _ in range(sum(map(len, groups.values()))):
        group = min((k for k in weights if used[k] < len(groups[k])), key=lambda k: used[k] / weights[k])
        yield groups[group][used[group]]
        used[group] += 1


def order(rows):
    languages = {}
    for lang in LANGS:
        scenes = defaultdict(list)
        for x in rows:
            if x["lang"] == lang:
                scenes[x["scenario"]].append(x)
        if not scenes:
            raise ValueError(f"no prompts for {lang}")
        for seq in scenes.values():
            seq.sort(key=lambda x: x["id"])
        languages[lang] = list(interleave(scenes, {k: len(v) ** 0.6 for k, v in sorted(scenes.items())}))
    return list(interleave(languages, dict(zip(LANGS, (6, 1, 1, 1, 1)))))


def stats(rows):
    ids = {r["id"] for r in rows}
    if len(ids) != len(rows) or any(
        hashlib.sha256(r["prompt"].encode()).hexdigest()[:20] != r["id"] for r in rows
    ):
        raise ValueError("unexpected or duplicate ids")
    return dict(
        sha256=hashlib.sha256(serialize(rows)).hexdigest(),
        rows=len(rows),
        languages=Counter(r["lang"] for r in rows),
        scenarios=Counter(r["scenario"] for r in rows),
        sources=Counter(r["source"] for r in rows),
    )


def split(path, expected):
    if file_sha256(path) != expected:
        raise ValueError(f"{path} differs from the locked split")
    rows = list(read(path))
    if serialize(rows) != path.read_bytes():
        raise ValueError(f"{path} has inconsistent JSON serialization")
    return rows


def build(out, test):
    from opencc import OpenCC

    converter = OpenCC("t2s")
    evaluation = {
        "validation": split(ROOT / "data/validation.jsonl", VAL_HASH),
        "test": split(test, TEST_HASH),
    }
    original = smoke()
    dedup = Dedup()
    for pool in [*evaluation.values(), original]:
        for r in pool:
            if dedup.add(r["prompt"]):
                raise ValueError("duplicate between fixed prompts")
    with ThreadPoolExecutor(3) as workers:
        paths = dict(zip(SOURCES, workers.map(download, SOURCES)))
    rows, skipped = [], {}
    for key, path in paths.items():
        skipped[key] = Counter()
        start = len(rows)
        rows.extend(extract(key, path, converter, dedup, skipped[key]))
        print(key, Counter(r["lang"] for r in rows[start:]), skipped[key], flush=True)
    train = order(original + rows)
    splits = dict(evaluation, train=train, smoke=original)
    for field in ("source", "id"):

        def keys(k):
            return {r[field] for r in splits[k]}

        if any(
            keys(a) & keys(b)
            for a, b in [("train", "test"), ("train", "validation"), ("validation", "test")]
        ):
            raise ValueError(f"split contamination: {field}")
    report = dict(
        splits={k: stats(v) for k, v in splits.items()},
        filtered=skipped,
        sources_sha256=file_sha256(ROOT / "data/sources.json"),
        dedup=dict(
            normalization="NFKC, casefold, decimal runs to 0, alphanumeric only",
            character_ngram=4,
            jaccard=0.60,
            containment=0.86,
            min_containment_shingles=16,
        ),
    )
    out.mkdir(parents=True, exist_ok=True)
    for name in ("train", "smoke", "validation"):
        path = out / (name + ".jsonl")
        payload = serialize(splits[name])
        if path.exists() and path.read_bytes() != payload:
            raise ValueError(f"existing split differs: {path}")
        path.write_bytes(payload)
    (out / "manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(report["splits"]["train"], indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / ".run/data/rebuilt")
    p.add_argument("--test", type=Path, default=ROOT / "data/test.jsonl")
    a = p.parse_args()
    build(a.out, a.test)
