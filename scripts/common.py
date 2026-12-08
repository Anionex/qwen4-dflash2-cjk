"""Token IDs are the interface across generation, feature replay and serving."""
import hashlib
import json
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parents[1]
LOCK = json.loads((ROOT / "configs/models.lock.json").read_text())
DMTP_MODES = frozenset(("dmtp", "dmtpft"))
TAPS = (19, 23, 27, 31, 35)
MASK = 248077


def tokenizer(path):
    from transformers import AutoTokenizer
    from fetch import valid
    path = Path(path)
    for key in ("config.json", "tokenization_qwen4.py", "encoding_qwen4.py",
                "tiktoken.model", "tokenizer_config.json"):
        if not valid(path / key, LOCK["teacher"]["files"][key]):
            raise ValueError(f"mismatched teacher tokenizer asset: {key}")
    tok = AutoTokenizer.from_pretrained(str(path), trust_remote_code=True, local_files_only=True)
    if tok.vocab_size != 248320 or tok.eos_token_id != 248046:
        raise ValueError("wrong Qwen4 tokenizer")
    return tok


def prompt_ids(tok, prompt):
    ids = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                  add_generation_prompt=True, tokenize=True,
                                  reasoning_effort="off", enable_thinking=False,
                                  return_dict=False)
    if not ids or not all(type(t) is int and 0 <= t < tok.vocab_size for t in ids):
        raise ValueError("bad prompt tokenization")
    if MASK in ids:
        raise ValueError("draft mask must never appear in prompt tokens")
    return ids


def token_hash(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}q", *ids)).hexdigest()


def read_rows(path):
    with open(path, encoding="utf8") as reader:
        for line in reader:
            if line.strip():
                yield json.loads(line)


def atomic_json(path, obj):
    path = Path(path)
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


if __name__ == "__main__":
    import sys
    tok = tokenizer(sys.argv[1])
    probes = {}
    for s in ["早安。", "おはようございます。", "안녕하세요.", "Good morning.", "print(42)"]:
        ids = prompt_ids(tok, s)
        decoded = tok.decode(ids)
        assert s in decoded and ids == tok.encode(decoded, add_special_tokens=False)
        probes[s] = dict(ids=ids, decoded=decoded, sha256=token_hash(ids))
    print(json.dumps(dict(revision=LOCK["teacher"]["revision"], vocab=tok.vocab_size,
                          mask_id=MASK, mask_display=tok.decode([MASK]),
                          mask_literal_ids=tok.encode("<|MASK|>", add_special_tokens=False),
                          taps=TAPS, capture_at=[i+1 for i in TAPS], probes=probes),
                     ensure_ascii=False, indent=2))
