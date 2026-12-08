"""Read unshifted token-aligned SpecForge features and plan reproducible visits."""
import hashlib
import json
import math
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch.nn.utils.rnn import pad_sequence

LANGS = ("zh", "ja", "ko", "en", "code")


@dataclass(frozen=True)
class Record:
    id: str
    lang: str
    scenario: str
    path: Path
    length: int
    supervised: int
    ids_hash: str


def index_records(index, config):
    """Check feature dimensions and supervision before allocating a model."""
    spec = config.spec_config.target_features
    width = spec.hidden_size * len(spec.target_layer_ids)
    records, ids_seen, streams_seen = [], set(), set()
    for line in index.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        ident = str(row["id"])
        path = (index.parent / row["path"]).resolve()
        if row["lang"] not in LANGS or ident in ids_seen:
            raise ValueError(f"invalid language or duplicate id in {index}: {ident}")
        with safe_open(path, framework="pt", device="cpu") as f:
            ids, mask = f.get_tensor("input_ids"), f.get_tensor("loss_mask")
            hidden = f.get_slice("hidden_states")
            if (ids.dtype != torch.long or ids.ndim != 1 or mask.shape != ids.shape
                    or hidden.get_shape() != [ids.numel(), width] or hidden.get_dtype() != "BF16"):
                raise ValueError(f"{ident}: expected int64 [L], mask [L], bf16 [L,{width}]")
            if ids.numel() > config.max_position_embeddings or ((ids < 0) | (ids >= config.vocab_size)).any():
                raise ValueError(f"{ident}: token or sequence out of range")
            if ((mask != 0) & (mask != 1)).any() or not (mask[:-1].bool() & mask[1:].bool()).any():
                raise ValueError(f"{ident}: need binary mask with adjacent supervised tokens")
            if (mask[:-1].bool() & ~mask[1:].bool()).any():
                raise ValueError(f"{ident}: expected a contiguous assistant suffix")
            digest = hashlib.sha256(ids.contiguous().numpy().tobytes()).hexdigest()
            if digest in streams_seen:
                raise ValueError(f"{ident}: duplicate token sequence in {index}")
            streams_seen.add(digest)
            ids_seen.add(ident)
            records.append(Record(ident, row["lang"], row["scenario"], path,
                                  ids.numel(), int(mask.sum()), digest))
    if not records:
        raise ValueError(f"no rows in {index}")
    return records


def assert_disjoint(train, val):
    for field in ("id", "path", "ids_hash"):
        if {getattr(r, field) for r in train} & {getattr(r, field) for r in val}:
            raise ValueError(f"train and validation overlap in {field}")


def parse_mix(value):
    items = [float(v) for v in value.split(",")]
    if len(items) != 5 or any(not math.isfinite(v) or v <= 0 for v in items):
        raise ValueError("mix must have five positive weights: zh,ja,ko,en,code")
    return {k: v / sum(items) for k, v in zip(LANGS, items)}


def visits(records, count, seed, mix=None):
    """Shuffle without replacement per pool. Optional mix balances supervised tokens."""
    rng = random.Random(seed)
    groups = ({k: [r for r in records if r.lang == k] for k in LANGS} if mix
              else {"all": list(records)})
    if not all(groups.values()):
        raise ValueError("a requested language has no training samples")
    pools, totals = {}, Counter()
    for _ in range(count):
        key = min(groups, key=lambda k: totals[k] / mix[k]) if mix else "all"
        if not pools.get(key):
            pools[key] = groups[key].copy()
            rng.shuffle(pools[key])
        row = pools[key].pop()
        totals[key] += row.supervised
        yield row


def cpu_batch(rows):
    tensors = [load_file(str(row.path)) for row in rows]
    batch = {k: pad_sequence([t[k] for t in tensors], batch_first=True)
             for k in ("input_ids", "hidden_states", "loss_mask")}
    batch["attention_mask"] = (
        torch.arange(batch["input_ids"].shape[1])[None, :] <
        torch.tensor([r.length for r in rows])[:, None]
    )
    return batch


def to_device(batch, device):
    return {k: t.to(device, non_blocking=True) for k, t in batch.items()}
