"""Audit unedited completions. Requires only the stdlib unless --teacher is set."""

import argparse
import hashlib
import json
import math
import re
import struct
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

LANGS = ("zh", "ja", "ko", "en", "code")
BUCKETS = ("short", "medium", "long")
DEFAULT_MIX = "60,10,10,10,10"
HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0003134f]")
KANA = re.compile(r"[\u3041-\u3096\u30a1-\u30fa\uff66-\uff9d]")
HANGUL = re.compile(r"[\u1100-\u11ff\u3131-\u318e\uac00-\ud7a3]")
WORD = re.compile(r"[A-Za-z]+")
EN = set(
    "a an and are as at be been but by can could do each for from get have has how if in into is it its let more of on one or our say so than that the their them then there these they this to two use was we what when where which while will with would you your".split()
)
SPECIAL = re.compile(r"<\|[^<>\n]{1,40}\|>|</?think>", re.I)
CODE = re.compile(
    r"(?im)^\s*(?:def\s+\w+\s*\(|(?:async\s+)?function\s*\*?\s*\w*\s*\(|"
    r"(?:export\s+)?(?:async )?(?:const|let|var|type|interface|class|enum|struct|impl|fn|func|package|import|namespace)\s+\w+|"
    r"(?:public|private|static|final|async|protected|constexpr|void|int|bool|double|long|using)\s+\w+|"
    r"from\s+\w+\s+import\s|#(?:include|!\s*/)|(?:with|select|create table|insert into)\s+\w+|"
    r"(?:[a-z_]\w*\s*<-\s*function\s*\(|[a-z_]\w*\s*=\s*(?:\[|\{|\(|\w+\())|"
    r"(?:for|if|while)\s*\(.+\)\s*\{|(?:for|if|while)\s+.+:\s*$|(?:return|assert)\s+.+[();\[\]{}=])"
)
FENCE = re.compile(
    r"```(?:python|py|c\+\+|cpp|c|java(?:script)?|go|rust|sql|js|tsx?|typescript|bash|sh|r|ruby|php|kotlin|swift|c#|csharp|scala)\s*\n",
    re.I,
)


def detect(text):
    """Classify conservative, visible script evidence, not semantic correctness."""
    text = unicodedata.normalize("NFKC", SPECIAL.sub(" ", text)).strip()
    han, kana, hangul = (len(p.findall(text)) for p in (HAN, KANA, HANGUL))
    words = WORD.findall(text.lower())
    latin = sum(map(len, words))
    cjk = han + kana + hangul
    matches = len(CODE.findall(text))
    if (FENCE.search(text) and matches) or (
        matches >= 1
        and cjk < 8
        and (matches >= 2 or re.search(r"\bdef \w+\(|\bfunction \w+\(|#include|#\!/", text))
    ):
        return "code"
    if cjk >= 4 and cjk * 3 >= latin:
        if hangul >= 3 and hangul >= 0.32 * cjk:
            return "ko"
        if kana >= 2 and kana >= 0.08 * cjk:
            return "ja"
        if han >= 4 and not kana and not hangul:
            return "zh"
    if len(words) >= 5 and latin >= 4 * cjk and sum(w in EN for w in words) >= 2:
        return "en"
    return "unknown"


def languages(text):
    raw = detect(text)
    if "</think>" in text:
        reasoning, final = text.rsplit("</think>", 1)
        return raw, detect(final), detect(reasoning), "delimited"
    if "<think>" in text:
        return raw, "unknown", raw, "open_think"
    return raw, raw, "unknown", "no_marker"


def parse_mix(value):
    parts = value.split(",")
    if "=" in value:
        pairs = [s.split("=", 1) for s in parts]
        if any(len(p) != 2 for p in pairs):
            raise ValueError("expected lang=weight")
        weights = {k.strip(): float(v) for k, v in pairs}
    else:
        weights = dict(zip(LANGS, map(float, parts)))
    if (
        len(parts) != len(LANGS)
        or set(weights) != set(LANGS)
        or any(not math.isfinite(v) or v <= 0 for v in weights.values())
    ):
        raise ValueError("expected five positive weights for zh,ja,ko,en,code")
    return {k: weights[k] / sum(weights.values()) for k in LANGS}


def read(path):
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"invalid JSON at {path}:{lineno}") from exc


def bucket_of(obj):
    n = len(obj["prompt_ids"]) + len(obj["output_ids"])
    if n <= 4096:
        return "short"
    if n <= 16384:
        return "medium"
    if n <= 32768:
        return "long"
    return "overflow"


def audit(paths, prompts, min_tokens, tok=None):
    if tok is not None:
        from common import LOCK, prompt_ids as encode_prompt
    expected = {}
    if isinstance(prompts, Path):
        prompts = [prompts]
    for p in (r for path in prompts for r in read(path)):
        if p["id"] in expected or p["lang"] not in LANGS:
            raise ValueError("duplicate prompt id or unknown language in allowed prompt list")
        expected[p["id"]] = p
    seen, answers, report, pools = set(), set(), [], defaultdict(list)
    for path in paths:
        for obj in read(path):
            key = obj["id"]
            ref = expected.get(key)
            if not ref or any(ref[k] != obj[k] for k in ("prompt", "lang", "scenario")):
                raise ValueError(f"{key}: generation is outside the specified prompt split or changed")
            text = obj["text"]
            output_ids, prompt_ids = obj["output_ids"], obj["prompt_ids"]
            if not isinstance(text, str) or not all(
                isinstance(ids, list) and all(type(t) is int and 0 <= t < 248320 for t in ids)
                for ids in (output_ids, prompt_ids)
            ):
                raise ValueError(f"{key}: invalid Qwen4 record")
            if tok is not None:
                if obj.get("teacher_revision", LOCK["teacher"]["revision"]) != LOCK["teacher"]["revision"]:
                    raise ValueError(f"{key}: teacher revision mismatch")
                if encode_prompt(tok, ref["prompt"]) != prompt_ids or tok.decode(output_ids) != text:
                    raise ValueError(f"{key}: raw token alignment mismatch")
            if "prompt_tokens" in ref and len(prompt_ids) != ref["prompt_tokens"]:
                raise ValueError(f"{key}: changed prompt length")
            if "prompt_sha256" in ref:
                stream = struct.pack(f"<{len(prompt_ids)}q", *prompt_ids)
                if hashlib.sha256(stream).hexdigest() != ref["prompt_sha256"]:
                    raise ValueError(f"{key}: changed prompt token IDs")
            raw_lang, visible, thought, marker = languages(text)
            normalized = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
            fingerprint = hashlib.sha256(normalized.encode()).hexdigest()
            reasons = []
            if 248077 in output_ids or 248077 in prompt_ids:
                reasons.append("draft_mask")
            if bucket_of(obj) == "overflow":
                reasons.append("context_overflow")
            if not prompt_ids:
                reasons.append("empty_prompt_ids")
            if len(output_ids) < min_tokens or not normalized:
                reasons.append("short_or_empty")
            if marker == "open_think":
                reasons.append("open_think")
            if visible != ref["lang"]:
                reasons.append("response_language")
            # In a marked response, keep a record of off-language reasoning too.
            # The full generated token stream, including any thought, is supervised.
            if raw_lang != ref["lang"]:
                reasons.append("stream_language")
            if key in seen:
                reasons.append("duplicate_id")
            if fingerprint in answers:
                reasons.append("duplicate_text")
            if not reasons:
                pools[ref["lang"]].append(obj)
                answers.add(fingerprint)
                seen.add(key)
            report.append(
                dict(
                    id=key,
                    lang=ref["lang"],
                    scenario=ref["scenario"],
                    tokens=len(output_ids),
                    prompt_tokens=len(prompt_ids),
                    sequence_tokens=len(output_ids) + len(prompt_ids),
                    bucket=bucket_of(obj),
                    stream_lang=raw_lang,
                    response_lang=visible,
                    thought_lang=thought,
                    markers=marker,
                    rejected=reasons,
                    output_sha256=hashlib.sha256(text.encode()).hexdigest(),
                )
            )
    return report, pools


def parse_bucket_mix(value):
    parts = [float(v) for v in value.split(",")]
    if len(parts) != len(BUCKETS) or any(not math.isfinite(v) or v < 0 for v in parts) or not sum(parts):
        raise ValueError("expected nonnegative weights for short,medium,long")
    return {k: w / sum(parts) for k, w in zip(BUCKETS, parts) if w}


def _take(seq, limit):
    """Use a deterministic prefix, then fill the remainder with whole records."""
    left = limit
    picked = []
    for i, x in enumerate(seq):
        length = len(x["output_ids"])
        if length > left:
            for y in sorted(seq[i:], key=lambda r: -len(r["output_ids"])):
                size = len(y["output_ids"])
                if size <= left:
                    picked.append(y)
                    left -= size
                if not left:
                    break
            break
        picked.append(x)
        left -= length
    return picked


def choose(pools, mix, tokens, bucket_mix=None):
    """Joint targets count only supervised tokens. Prompt lengths determine bins."""
    weights = {(b, k): bw * mix[k] for b, bw in (bucket_mix or {"all": 1.0}).items() for k in LANGS}
    groups = {cell: [] for cell in weights}
    for k, seq in pools.items():
        for x in seq:
            cell = (bucket_of(x) if bucket_mix else "all", k)
            if cell in groups:
                groups[cell].append(x)
    sizes = {cell: [len(x["output_ids"]) for x in seq] for cell, seq in groups.items()}
    available = {c: sum(v) for c, v in sizes.items()}
    minima = {c: min(v, default=0) for c, v in sizes.items()}
    minimum = sum(minima.values())
    missing = ["/".join(c) for c in groups if not available[c]]
    nominal = math.floor(min(available[c] / weights[c] for c in weights) + 1e-6)
    budget = min(tokens, max(minimum, nominal))
    # If a small pilot cannot hit the exact proportions, reserve one sample
    # in every active cell and expose the realized proportions to the caller.
    surplus = {c: max(0, budget * w - minima[c]) for c, w in weights.items()}
    norm = sum(surplus.values())
    limits = {
        c: minima[c] + math.floor((budget - minimum) * surplus[c] / norm + 1e-6) if norm else minima[c]
        for c in weights
    }
    picked = {c: _take(groups[c], limits[c]) if not missing and budget >= minimum else [] for c in groups}
    used, offsets, result = Counter(), Counter(), []
    while True:
        active = [c for c, rows in picked.items() if offsets[c] < len(rows)]
        if not active:
            break
        cell = min(active, key=lambda c: used[c] / weights[c])
        x = picked[cell][offsets[cell]]
        result.append(x)
        offsets[cell] += 1
        used[cell] += len(x["output_ids"])
    n = sum(used.values())
    totals = {k: sum(used[c] for c in groups if c[1] == k) for k in LANGS}
    bins = {b: 0 for b in BUCKETS}
    for x in result:
        bins[bucket_of(x)] += len(x["output_ids"])
    summary = dict(
        target_tokens=tokens,
        requested_mix=mix,
        requested_bucket_mix=bucket_mix,
        available_tokens={k: sum(available[c] for c in groups if c[1] == k) for k in LANGS},
        common_budget=budget,
        minimum_cover_tokens=minimum,
        missing_cells=missing,
        available_shortfall={
            "/".join(c): max(0, math.floor(tokens * w) - available[c]) for c, w in weights.items()
        },
        cells={
            "/".join(c): dict(
                available=available[c], requested=tokens * w, selected=used[c], records=offsets[c]
            )
            for c, w in weights.items()
        },
        selected=len(result),
        tokens=n,
        selected_tokens=totals,
        selected_bucket_tokens=bins,
        realized_mix={k: v / n if n else 0.0 for k, v in totals.items()},
        realized_bucket_mix={k: v / n if n else 0.0 for k, v in bins.items()},
    )
    if n > tokens:
        raise ValueError("selection exceeded budget")
    return result, summary


def write_jsonl(path, rows):
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    temp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path, nargs="+")
    p.add_argument(
        "--prompts", type=Path, required=True, action="append", help="repeat for each allowed prompt pool"
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--teacher", type=Path, help="verify each raw token stream with the locked tokenizer")
    p.add_argument("--tokens", type=int, default=750000)
    p.add_argument("--mix", default=DEFAULT_MIX)
    p.add_argument(
        "--bucket-mix", help="relative supervised-token shares for <=4096, <=16384, <=32768, e.g. 60,25,15"
    )
    p.add_argument("--min-tokens", type=int, default=16)
    p.add_argument("--audit-only", action="store_true")
    args = p.parse_args()
    if args.tokens <= 0 or args.min_tokens < 1:
        p.error("tokens and min-tokens must be positive")
    for name in ("selected.jsonl", "audit.jsonl", "summary.json"):
        if (args.out / name).resolve() in {x.resolve() for x in args.raw + args.prompts}:
            p.error("refusing to overwrite an input file")
    mix = parse_mix(args.mix)
    buckets = parse_bucket_mix(args.bucket_mix) if args.bucket_mix else None
    tok = None
    if args.teacher:
        from common import tokenizer

        tok = tokenizer(args.teacher)
    report, pools = audit(args.raw, args.prompts, args.min_tokens, tok)
    if not report:
        p.error("no generation records")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.audit_only:
        selected, summary = [], {}
    else:
        selected, summary = choose(pools, mix, args.tokens, buckets)
    ids = {x["id"] for x in selected}
    for r in report:
        r["selected"] = not r["rejected"] and r["id"] in ids
    summary.update(
        rows=len(report),
        min_tokens=args.min_tokens,
        token_alignment_checked=tok is not None,
        accepted=sum(not r["rejected"] for r in report),
        rejected_reasons=Counter(s for r in report for s in r["rejected"]),
        languages=Counter(r["lang"] for r in report),
        **{
            field: Counter(f"{r['lang']}->{r[field]}" for r in report)
            for field in ("stream_lang", "response_lang", "thought_lang", "markers")
        },
        observed_stream_tokens={
            k: sum(r["tokens"] for r in report if r["stream_lang"] == k) for k in (*LANGS, "unknown")
        },
        accepted_cells=Counter(f"{r['bucket']}/{r['lang']}" for r in report if not r["rejected"]),
        prompts_sha256=[hashlib.sha256(path.read_bytes()).hexdigest() for path in args.prompts],
    )
    write_jsonl(args.out / "audit.jsonl", report)
    if not args.audit_only:
        write_jsonl(args.out / "selected.jsonl", selected)
    out = json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    (args.out / "summary.json").write_text(out, encoding="utf-8")
    print(out, end="")
    if not args.audit_only and not all(summary["selected_tokens"].values()):
        p.error("cannot cover every requested cell within the chosen budget; check summary.json")


if __name__ == "__main__":
    main()
