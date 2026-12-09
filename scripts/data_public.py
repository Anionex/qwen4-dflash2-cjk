"""Build a deterministic decode-speed supplement from seven pinned benchmark sources.

Only prompt fields enter the output. This is a custom, zero-shot timing subset.
The selection algorithm never uses generated answers, labels or model scores.
"""

import argparse
import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common import LOCK, prompt_ids, read_rows, token_hash, tokenizer
from data_build import stats
from data_sources import ROOT, fetch_file, file_sha256
from prompts_filter import Dedup, EXCLUDE, EXTRA, canonical
from prompts_smoke import row, serialize

SPEC = ROOT / "data/public_sources.json"
SOURCES = json.loads(SPEC.read_text())
SEED = "cjk-public-v1"
# Registration order also establishes precedence within translated source groups.
PLAN = {
    "validation": [
        ("zh", "MGSM", 7),
        ("ja", "MGSM", 5),
        ("ko", "KMMLU", 5),
        ("en", "GSM8K", 6),
        ("code", "MBPP", 5),
    ],
    "test": [
        ("zh", "MGSM", 18),
        ("zh", "MMMLU", 10),
        ("ja", "MGSM", 10),
        ("ja", "MMMLU", 4),
        ("ko", "KMMLU", 6),
        ("ko", "MMMLU", 8),
        ("en", "GSM8K", 8),
        ("en", "MT-Bench", 4),
        ("code", "HumanEval", 12),
    ],
}
INSTRUCTIONS = {
    "zh": "请用中文简要说明解法，列出必要的计算，并在最后给出答案。",
    "ja": "解き方と必要な計算を日本語で簡潔に説明し、最後に答えを示してください。",
    "ko": "풀이 방법과 필요한 계산을 한국어로 간단히 설명하고 마지막에 답을 제시해 주세요.",
    "en": "Explain the solution briefly in English. Show the relevant calculations and give the final answer.",
}
MISSING_MEDIA = re.compile(
    r"如图|下图|图中|上图|图示|右图|左图|图表|下表|上表|下の図|図の|右図|左図|上の図|"
    r"グラフ|次の図|次の表|下の表|次のグラフ|그림|그래프|다음 표|아래 표|위의 표|도표|"
    r"shown below|in the figure|in the diagram|\[image\]|<image>",
    re.I,
)


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def fetch(pair):
    key, name = pair
    source = SOURCES[key]
    spec = {**source["files"][name], "repo": source["repo"], "revision": source["revision"], "file": name}
    path = ROOT / ".run/data/public" / (key + "_" + name.replace("/", "_"))
    return fetch_file(spec, path)


def load_sources():
    names = [(k, name) for k, source in SOURCES.items() for name in source["files"]]
    with ThreadPoolExecutor(3) as workers:
        return dict(zip(names, workers.map(fetch, names)))


def parquet(files, key, lang, split, *fields):
    import pyarrow.parquet as pq

    path = files[key, f"{lang}/{split}-00000-of-00001.parquet"]
    return pq.read_table(path, columns=list(fields)).to_pylist()


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


def choice(x, question):
    return "\n".join([x[question]] + [f"{label}. {x[label]}" for label in "ABCD"])


def gsm_group(english):
    return "gsm8k/" + sha(canonical(english))


def candidates(files, split, lang, benchmark):
    """Yield (source ID, source group, scenario, original body, framed prompt, English anchor)."""
    which = "train" if split == "validation" else "test"
    if benchmark in {"MGSM", "GSM8K"}:
        english = parquet(files, "mgsm", "en", which, "question")
        if benchmark == "MGSM":
            rows = parquet(files, "mgsm", lang, which, "question")
            if len(english) != len(rows):
                raise ValueError("MGSM translation row count mismatch")
            for i, x in enumerate(rows):
                body, anchor = x["question"], english[i]["question"]
                yield (
                    f"{lang}/{which}/{i}",
                    gsm_group(anchor),
                    "reasoning",
                    body,
                    body + "\n\n" + INSTRUCTIONS[lang],
                    anchor,
                )
        else:
            translated = {gsm_group(x["question"]) for x in english}
            rows = parquet(files, "gsm8k", "main", which, "question")
            groups = {gsm_group(x["question"]) for x in rows}
            if split == "test" and not translated <= groups:
                raise ValueError("MGSM alignment with GSM8K failed")
            for i, x in enumerate(rows):
                body = x["question"]
                group = gsm_group(body)
                if group not in translated:
                    yield (
                        f"main/{which}/{i}",
                        group,
                        "reasoning",
                        body,
                        body + "\n\n" + INSTRUCTIONS[lang],
                        "",
                    )
    elif benchmark == "MMMLU":
        region = {"zh": "ZH-CN", "ja": "JA-JP", "ko": "KO-KR"}[lang]
        for x in csv_rows(files["mmmlu", f"test/mmlu_{region}.csv"]):
            if x["Subject"] == "elementary_mathematics":
                sid = x["Subject"] + "/" + x[""]
                body = choice(x, "Question")
                yield (
                    f"{region}/test/{sid}",
                    "mmmlu/" + sid,
                    "multiple_choice",
                    body,
                    body + "\n\n" + INSTRUCTIONS[lang],
                    "",
                )
    elif benchmark == "KMMLU":
        for part in ["dev", "train"] if split == "validation" else ["test"]:
            for i, x in enumerate(csv_rows(files["kmmlu", f"data/math-{part}.csv"])):
                sid = f"math/{part}/{i}"
                body = choice(x, "question")
                yield (sid, "kmmlu/" + sid, "multiple_choice", body, body + "\n\n" + INSTRUCTIONS[lang], "")
    elif benchmark == "MT-Bench":
        for x in read_rows(files["mtbench", "raw/question.jsonl"]):
            if x["category"] == "writing":
                sid = str(x["question_id"])
                body = x["prompt"][0]
                yield sid + "/turn1", "mtbench/" + sid, "writing", body, body, ""
    elif benchmark == "MBPP":
        for x in parquet(files, "mbpp", "full", "validation", "task_id", "text"):
            sid, body = str(x["task_id"]), x["text"]
            prefix = "Write Python code with two example assertions. Return only Python source.\n\n"
            yield "full/validation/" + sid, "mbpp/" + sid, "coding", body, prefix + body, ""
    elif benchmark == "HumanEval":
        for x in parquet(files, "humaneval", "openai_humaneval", "test", "task_id", "prompt"):
            sid, body = x["task_id"], x["prompt"]
            prefix = "Complete the following Python function. Return the completed source only.\n\n"
            yield "test/" + sid, "humaneval/" + sid, "coding", body, prefix + body, ""
    else:
        raise ValueError(benchmark)


def prohibited(text):
    t = unicodedata.normalize("NFKC", text)
    return bool(EXCLUDE.search(t) or EXTRA.search(t) or MISSING_MEDIA.search(t))


def select(files, tok, *, plans=None):
    dedup, groups = Dedup(), {}
    chosen = defaultdict(list)
    for split, plan in (PLAN if plans is None else plans).items():
        for lang, benchmark, quota in plan:

            def rank(item):
                sid = item[0]
                fallback = benchmark == "KMMLU" and "/train/" in sid
                return fallback, sha(f"{SEED}|{lang}-{benchmark}|{sid}")

            pool = sorted(candidates(files, split, lang, benchmark), key=rank)
            count = 0
            for sid, group, scene, body, prompt, anchor in pool:
                if group in groups and not (split == groups[group] == "validation" and benchmark == "MGSM"):
                    continue
                if prohibited(body) or prohibited(anchor) or len(canonical(body)) < 12:
                    continue
                if dedup.add(body, check_only=True) or dedup.add(prompt, check_only=True):
                    continue
                ids = prompt_ids(tok, prompt)
                if len(ids) > 3500:
                    continue
                # The validation few-shot pool has only eight aligned MGSM groups.
                # Allow parallel validation translations, never a split crossing.
                if anchor and group not in groups and dedup.add(anchor, check_only=True):
                    continue
                for text in sorted(set([body, prompt, anchor]) - {""}):
                    dedup.add(text, force=True)
                groups[group] = split
                key = benchmark.lower().replace("-", "")
                obj = row(lang, scene, prompt, key)
                obj.update(
                    benchmark=benchmark,
                    source_id=sid,
                    source_group=group,
                    prompt_tokens=len(ids),
                    prompt_sha256=token_hash(ids),
                )
                chosen[split].append(obj)
                count += 1
                if count == quota:
                    break
            if count != quota:
                raise ValueError(f"insufficient eligible items: {split}/{lang}/{benchmark} {count}/{quota}")
    for rows in chosen.values():
        rows.sort(key=lambda r: sha(SEED + "|" + r["id"]))
    return chosen, dedup


def screen_existing(data, sealed, dedup):
    """Read locked prompts only to reject contamination. No test text is logged."""
    checked = {}
    for name in ("manifest.json", "long_manifest.json"):
        splits = json.loads((data / name).read_text())["splits"]
        for split, m in sorted(splits.items()):
            if split != "smoke":  # smoke is already part of the training corpus
                checked[split] = m["sha256"]
    for probe in ("probe32k", "probe32k_safe"):
        checked[probe] = file_sha256(data / (probe + ".jsonl"))
    for split, digest in checked.items():
        directory = sealed if split.startswith("test") else data
        path = directory / (split + ".jsonl")
        if file_sha256(path) != digest:
            raise ValueError(f"{split} checksum mismatch")
        for record in read_rows(path):
            overlap = dedup.add(record["prompt"], check_only=True)
            if overlap:
                raise ValueError(f"{overlap} overlap with {split}")
        print(f"{split}: no cross-set overlap", flush=True)
    return checked


def save(path, payload, private=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"refusing to replace {path}")
        return
    with path.open("xb") as f:
        if private:
            path.chmod(0o400)
        f.write(payload)


def json_bytes(obj):
    return (json.dumps(obj, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode()


def build(a):
    chosen, dedup = select(load_sources(), tokenizer(a.teacher))
    checked = screen_existing(a.data, a.reference_sealed, dedup)
    ids = {
        name: [{k: r[k] for k in ("id", "lang", "benchmark", "source_id", "source_group")} for r in rows]
        for name, rows in chosen.items()
    }
    report = dict(
        seed=SEED,
        revision=LOCK["teacher"]["revision"],
        sources_sha256=file_sha256(SPEC),
        screened_sha256=checked,
        ids_sha256=hashlib.sha256(json_bytes(ids)).hexdigest(),
        splits={},
    )
    for name, rows in chosen.items():
        lengths = [r["prompt_tokens"] for r in rows]
        details = stats(rows)
        details.update(
            min=min(lengths),
            max=max(lengths),
            tokens=sum(lengths),
            groups=len({r["source_group"] for r in rows}),
            by_language_benchmark=Counter(r["lang"] + "/" + r["benchmark"] for r in rows),
        )
        report["splits"][name + "_public"] = details
    for expected, payload in [(a.ids, ids), (a.manifest, report)]:
        if expected and json.loads(expected.read_text()) != payload:
            raise ValueError(f"{expected} differs from reconstructed selection")
    save(a.out / "validation_public.jsonl", serialize(chosen["validation"]))
    save(a.sealed / "test_public.jsonl", serialize(chosen["test"]), private=True)
    save(a.sealed / "public_ids.json", json_bytes(ids), private=True)
    save(a.out / "public_manifest.json", json_bytes(report))
    print(json.dumps(report["splits"], indent=2, sort_keys=True))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teacher", type=Path, required=True)
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--reference-sealed", type=Path, default=ROOT / "data")
    p.add_argument("--out", type=Path, default=ROOT / ".run/data/public-rebuilt")
    p.add_argument("--sealed", type=Path, default=ROOT / ".run/data/public-rebuilt/sealed")
    p.add_argument("--ids", type=Path, help="require exact equality with a published selection index")
    p.add_argument("--manifest", type=Path, help="require exact equality with a published manifest")
    build(p.parse_args())
