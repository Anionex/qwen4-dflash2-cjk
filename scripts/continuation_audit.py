"""Inspect local, non-held-out teacher continuations without editing their text or token IDs.

Usage: python scripts/continuation_audit.py warm=raw.jsonl cool=other.jsonl --out audit.json
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import tempfile
import unicodedata

from data_audit import HAN, HANGUL, KANA, LANGS, SPECIAL, bucket_of, languages, read

EOS = 248046
NAME = re.compile(r"[A-Za-z0-9_.:-]{1,128}")
PROSE = re.compile(r"```.*?(?:```|\Z)|~~~.*?(?:~~~|\Z)|`[^`\n]*`|https?://\S+", re.S | re.I)
LATIN = re.compile(r"[a-zA-Z]{3,}")
PHRASE = re.compile(r"[A-Za-z]{3,}(?:[ \t/-]+[A-Za-z]{2,})+")
OTHER_SCRIPT = re.compile(r"[\u0370-\u052f\u0590-\u06ff\u0900-\u097f\u0e00-\u0e7f]{2,}")
SIGNALS = (
    "hit_cap", "early_stop", "under_16_tokens", "under_32_tokens", "stream_mismatch",
    "response_mismatch", "thought_mismatch", "think_marker", "open_think",
    "fffd_tail", "fffd_interior", "latin_word", "latin_phrase", "latin_touching_cjk",
    "other_cjk", "other_script", "short_cycle", "cycle_at_end", "repeated_span",
    "duplicate_text", "heading", "unclosed_fence", "engine_text_diff", "stop_without_eos",
)
NOTES = {
    "scope": "Overlapping descriptive indicators only. No scores or row filtering.",
    "bucket": "Actual prompt plus output IDs. Short <=4096, medium <=16384, long <=32768.",
    "tokens": "Generated IDs, including a terminating EOS when present.",
    "hit_cap": "Reported length finish or actual count equal to max_new_tokens.",
    "early_stop": "Reported stop strictly before a known max_new_tokens.",
    "mixed": "For CJK prose, Latin words have 3+ letters. Phrases contain multiple words. "
             "Adjacency means direct contact with a CJK character. Exclude fences, inline code and URLs. "
             "Names, technical terms, quotations and language exercises can trigger these indicators.",
    "other_cjk": "At least 2 kana or Hangul characters outside the target script, or 4 Han characters "
                 "in Korean or English. Han alone cannot distinguish Japanese and Chinese.",
    "fffd": "A terminal run of U+FFFD after ignoring special markers and trailing whitespace is separate "
            "from interior occurrences. Check raw IDs before inferring corruption.",
    "cycles": "Exact 1-16 token period spanning at least three cycles and 18 tokens. "
              "Repeated span means the same 12-token sequence occurs at least three times without overlap. "
              "Tables and source code can trigger both.",
    "duplicates": "NFKC, case-folded, whitespace-normalized text excluding special markers. "
                  "All copies are counted. Within paired reports the search is limited to matched IDs.",
    "comparison": "Each pair uses its ID intersection, independent of row order. Only the first run "
                  "is the reference. Signal transitions describe occurrence, not improvement.",
}


def nonsealed(path):
    actual = path.expanduser().resolve()
    if any(p.lower() in {"sealed", "heldout", "held-out", "test", "test_public", "test_long"}
           for p in actual.parts) or re.match(r"^(?:test|heldout|sealed)(?:[._-]|$)", actual.name, re.I):
        raise ValueError("refusing a held-out path")
    return actual


def periodic(ids):
    """Count matching shifted tokens in linear time per candidate period."""
    best = 0
    tail = False
    for period in range(1, min(16, len(ids)//3) + 1):
        run = 0
        threshold = max(18, 3*period)
        for i in range(period, len(ids)):
            run = run+1 if ids[i] == ids[i-period] else 0
            if period + run >= threshold:
                best = max(best, period+run)
                tail |= i == len(ids)-1
    return best, tail


def repeated_span(ids):
    seen = {}
    for start in range(len(ids)-11):
        key = tuple(ids[start:start+12])
        pos, n = seen.get(key, (-12, 0))
        if start >= pos + 12:
            if n == 2:
                return True
            seen[key] = start, n+1
    return False


def script_hints(text, lang):
    if lang == "code":
        return set(), 0
    prose = PROSE.sub(" ", text)
    hints = set()
    words = list(LATIN.finditer(prose)) if lang in ("zh", "ja", "ko") else []
    if words:
        hints.add("latin_word")
        if PHRASE.search(prose):
            hints.add("latin_phrase")
        for word in words:
            adjacent = prose[max(0, word.start()-1):word.start()] + prose[word.end():word.end()+1]
            if any(pat.search(adjacent) for pat in (HAN, KANA, HANGUL)):
                hints.add("latin_touching_cjk")
                break
    if ((lang != "ja" and len(KANA.findall(prose)) >= 2)
            or (lang != "ko" and len(HANGUL.findall(prose)) >= 2)
            or (lang in {"ko", "en"} and len(HAN.findall(prose)) >= 4)):
        hints.add("other_cjk")
    if OTHER_SCRIPT.search(prose):
        hints.add("other_script")
    return hints, len(words)


def digest(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).digest()


@dataclass
class Observation:
    key: str
    lang: str
    bucket: str
    source: str
    prompt_tokens: int
    tokens: int
    finish: str
    stream: str
    response: str
    marker: str
    sampling: tuple
    identity: tuple
    output_hash: bytes
    text_hash: bytes
    signals: set
    latin_words: int
    repeat_tokens: int


def observe(row):
    if any(re.search(r"(?i)^(?:test|sealed|held[-_]?out)(?:$|[_-])", str(row.get(k, "")))
           for k in ("split", "suite", "role")):
        raise ValueError("held-out row metadata")
    key, lang, text = row["id"], row["lang"], row["text"]
    if not isinstance(key, str) or not NAME.fullmatch(key) or lang not in LANGS or not isinstance(text, str):
        raise ValueError("invalid ID, language or decoded text")
    prompt, output = row["prompt_ids"], row["output_ids"]
    if not all(isinstance(ids, list) and all(type(t) is int and 0 <= t < 248320 for t in ids)
               for ids in (prompt, output)) or not prompt:
        raise ValueError(f"invalid token stream for {key}")
    source = row.get("source") or row.get("benchmark") or row.get("suite") or "unknown"
    if not isinstance(source, str) or not re.fullmatch(r"[A-Za-z0-9_.:+-]+(?:/[A-Za-z0-9_.:+-]+)?", source):
        source = "other"
    settings = row.get("sampling") or {}
    sample = tuple(settings.get(k) for k in ("temperature", "top_p", "top_k", "max_new_tokens"))
    if any(x is not None and (type(x) not in (int, float) or not math.isfinite(x)) for x in sample):
        raise ValueError(f"invalid sampling setting for {key}")
    n, cap = len(output), sample[-1]
    if cap is not None and (type(cap) is not int or cap < 1 or n > cap):
        raise ValueError(f"invalid output budget for {key}")
    reason = row.get("finish_reason")
    finish = reason.get("type") if isinstance(reason, dict) else reason
    if finish not in ("length", "stop", "abort"):
        finish = "unknown"
    stream, response, thought, marker = languages(text)
    body = SPECIAL.sub(" ", text).strip()
    clean = unicodedata.normalize("NFKC", body)
    signals, latin = script_hints(clean, lang)
    generated = output[:-1] if output and output[-1] == EOS else output
    repeat, tail = periodic(generated)
    flags = {
        "hit_cap": finish == "length" or n == cap,
        "early_stop": finish == "stop" and cap is not None and n < cap,
        "under_16_tokens": n < 16, "under_32_tokens": n < 32,
        "stream_mismatch": stream != lang, "response_mismatch": response != lang,
        "thought_mismatch": marker == "delimited" and thought not in (lang, "unknown"),
        "think_marker": bool(re.search(r"</?think>", text, re.I)), "open_think": marker == "open_think",
        "fffd_tail": body.endswith("\ufffd"), "fffd_interior": "\ufffd" in body.rstrip("\ufffd"),
        "short_cycle": repeat > 0, "cycle_at_end": tail, "repeated_span": repeated_span(generated),
        "heading": bool(re.match(r"#{1,6}[ \t]+", body)),
        "unclosed_fence": body.count("```") % 2 == 1 or body.count("~~~") % 2 == 1,
        "engine_text_diff": "engine_text" in row and row["engine_text"] != text,
        "stop_without_eos": finish == "stop" and (not output or output[-1] != EOS),
    }
    signals.update(k for k, v in flags.items() if v)
    normalized = " ".join(clean.casefold().split())
    identity = (lang, digest(prompt), row.get("teacher_revision"), row.get("scenario"),
                hashlib.sha256(row.get("prompt", "").encode()).digest())
    return Observation(key, lang, bucket_of(row), source, len(prompt), n, finish, stream, response,
                       marker, sample, identity, digest(output), hashlib.sha256(normalized.encode()).digest(),
                       signals, latin, repeat)


def load_run(path):
    result, duplicates = {}, defaultdict(list)
    for row in read(nonsealed(path)):
        obs = observe(row)
        if obs.key in result:
            raise ValueError(f"duplicate ID within run: {obs.key}")
        result[obs.key] = obs
        duplicates[obs.text_hash].append(obs)
    if not result:
        raise ValueError("empty input")
    for group in duplicates.values():
        if len(group) > 1:
            for obs in group:
                obs.signals.add("duplicate_text")
    return result


def stats(rows):
    counts = Counter(signal for row in rows for signal in row.signals)
    latin_words = sum(r.latin_words for r in rows)
    cjk_tokens = sum(r.tokens for r in rows if r.lang in {"zh", "ja", "ko"})
    return dict(rows=len(rows), tokens=sum(r.tokens for r in rows),
                prompt_tokens=sum(r.prompt_tokens for r in rows),
                min_output_tokens=min((r.tokens for r in rows), default=None),
                max_output_tokens=max((r.tokens for r in rows), default=None),
                finish=Counter(r.finish for r in rows), stream_lang=Counter(r.stream for r in rows),
                response_lang=Counter(r.response for r in rows), markers=Counter(r.marker for r in rows),
                latin_words=latin_words,
                latin_words_per_1k_cjk_output_tokens=1000*latin_words/cjk_tokens if cjk_tokens else None,
                longest_cycle_tokens=max((r.repeat_tokens for r in rows), default=0),
                signals={k: counts[k] for k in SIGNALS})


def grouped(rows):
    cells, languages_only, lengths = defaultdict(list), defaultdict(list), defaultdict(list)
    for row in rows:
        cells[row.lang, row.bucket, row.source].append(row)
        languages_only[row.lang].append(row)
        lengths[row.bucket].append(row)
    return dict(all=stats(rows), by_language={k: stats(v) for k, v in sorted(languages_only.items())},
                by_bucket={k: stats(v) for k, v in sorted(lengths.items())},
                cells=[dict(lang=k[0], bucket=k[1], source=k[2], **stats(v)) for k, v in sorted(cells.items())])


def summarize(run):
    rows = list(run.values())
    settings = Counter(r.sampling for r in rows)
    return dict(**grouped(rows),
                sampling=[dict(temperature=k[0], top_p=k[1], top_k=k[2], max_new_tokens=k[3], rows=n)
                          for k, n in settings.items()],
                ids_by_signal={s: sorted(r.key for r in rows if s in r.signals) for s in SIGNALS})


def compare(left, right, require_paired=False):
    a, b = set(left), set(right)
    keys = sorted(a & b)
    if not keys or (require_paired and a != b):
        raise ValueError("runs have no shared IDs or incomplete required pairing")
    for key in keys:
        if left[key].identity != right[key].identity:
            raise ValueError(f"prompt, language, scenario or teacher mismatch for {key}")

    def matched(run):
        frequency = Counter(run[k].text_hash for k in keys)
        return {k: (run[k] if frequency[run[k].text_hash] > 1 else
                    replace(run[k], signals=run[k].signals - {"duplicate_text"})) for k in keys}

    left, right = matched(left), matched(right)
    changes = {}
    for signal in SIGNALS:
        first = [k for k in keys if signal in left[k].signals and signal not in right[k].signals]
        second = [k for k in keys if signal in right[k].signals and signal not in left[k].signals]
        if first or second:
            changes[signal] = dict(reference_only_rows=len(first), other_only_rows=len(second),
                                   reference_only=first, other_only=second)
    return dict(shared_rows=len(keys), reference_only_ids=sorted(a-b), other_only_ids=sorted(b-a),
                equal_output_ids=sum(left[k].output_hash == right[k].output_hash for k in keys),
                moved_bucket_ids=[k for k in keys if left[k].bucket != right[k].bucket],
                reference=grouped([left[k] for k in keys]), other=grouped([right[k] for k in keys]),
                changed_signals=changes)


def analyze(inputs, require_paired=False):
    runs = {}
    for i, item in enumerate(inputs, 1):
        label, sep, value = item.partition("=")
        if not sep:
            label, value = f"run{i}", item
        if not NAME.fullmatch(label) or label in runs:
            raise ValueError("run labels must be unique simple names")
        runs[label] = load_run(Path(value))
    first = next(iter(runs))
    return dict(schema=1, notes=NOTES, runs={k: summarize(v) for k, v in runs.items()},
                reference=first, comparisons={k: compare(runs[first], v, require_paired)
                                               for k, v in runs.items() if k != first})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", metavar="[NAME=]RAW.jsonl")
    parser.add_argument("--out", type=Path, help="write aggregate JSON, default stdout")
    parser.add_argument("--require-paired", action="store_true", help="fail unless ID sets are identical")
    args = parser.parse_args()
    try:
        if args.out:
            target = nonsealed(args.out)
            sources = {Path(s.partition("=")[2] if "=" in s else s).expanduser().resolve() for s in args.inputs}
            if target.suffix != ".json" or target in sources or args.out.is_symlink():
                raise ValueError("choose a fresh JSON output separate from the raw inputs")
        result = analyze(args.inputs, args.require_paired)
        payload = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
        if args.out:
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent, delete=False) as f:
                f.write(payload)
                temp = Path(f.name)
            temp.replace(target)
        else:
            print(payload, end="")
    except (KeyError, ValueError, TypeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
