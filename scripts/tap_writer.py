"""Single-worker SGLang extension. Only complete, contiguous replays can be saved."""
import json
import os
from pathlib import Path

import torch
from safetensors.torch import save_file

from common import LOCK, TAPS, token_hash

# TP=1. An active chunked replay is deliberately limited to one sequence.
_parts = {}


def store_batch(root, layers, ids, positions, batch, taps):
    plan_file = Path(root) / "active.json"
    if not batch.forward_mode.is_extend() or not plan_file.exists():
        return
    plan = json.loads(plan_file.read_text())
    if tuple(layers) != tuple(i + 1 for i in TAPS) or len(taps) != len(TAPS):
        raise RuntimeError(f"wrong Qwen4 capture order: {layers}, {len(taps)}")
    lengths = batch.extend_seq_lens_cpu
    prefixes = batch.extend_prefix_lens_cpu
    if not lengths or len(prefixes) != len(lengths):
        raise RuntimeError("missing replay offsets")
    n = sum(lengths)
    if any(t.dtype != torch.bfloat16 or t.shape[-1] != 2048 or t.shape[0] < n for t in taps):
        raise RuntimeError("wrong auxiliary tensor dtype, width or token count")
    values = torch.cat([t[:n] for t in taps], dim=-1)
    # Finite check in bounded slices to avoid materializing a second full 32K tensor.
    if not all(torch.isfinite(block).all() for block in values.split(2048)):
        raise ValueError("non-finite teacher features")
    values = values.cpu()
    ids = ids[:n].long().cpu()
    positions = positions[..., :n].long().cpu()
    start = 0
    for length, offset in zip(lengths, prefixes):
        end = start + length
        row_ids = ids[start:end].contiguous()
        features = values[start:end].contiguous()
        pos = torch.arange(offset, offset + length)
        if not length or not (positions[..., start:end] == pos).all():
            raise RuntimeError("nonconsecutive replay positions")
        start = end
        if len(plan) == 1:
            key = next(iter(plan))
        else:
            key = token_hash(row_ids.tolist())
        if key not in plan:
            raise RuntimeError(f"unplanned or truncated replay tokens: {length} {key}")
        spec = plan[key]
        cut, total = spec["cut"], spec["length"]
        chunks = [length]
        if offset or length != total:
            if len(plan) != 1 or len(lengths) != 1 or spec["chunk_size"] <= 0:
                raise RuntimeError("partial replay outside a single-request chunk plan")
            if row_ids.tolist() != spec["ids"][offset:offset+length]:
                raise RuntimeError("chunk token mismatch")
            state = _parts.setdefault((root, key), [0, [], []])
            if state[0] != offset or offset + length > total:
                raise RuntimeError("missing, reordered, or duplicated chunk")
            state[0] += length
            state[1].append(row_ids)
            state[2].append(features)
            if state[0] < total:
                continue
            _parts.pop((root, key))
            chunks = [len(chunk) for chunk in state[1]]
            row_ids = torch.cat(state[1])
            features = torch.cat(state[2])
        if len(row_ids) != total or token_hash(row_ids.tolist()) != key or not 0 < cut < total:
            raise RuntimeError("mismatched sequence or supervision boundary")
        dst = Path(root) / f"{key}.safetensors"
        tmp = dst.with_suffix(f".{os.getpid()}.tmp")
        save_file({"input_ids": row_ids, "hidden_states": features,
                   "loss_mask": (torch.arange(total) >= cut).long()}, tmp,
                  metadata={"input_sha256": key, "tap_ids": json.dumps(TAPS),
                            "layer_inputs": json.dumps(list(layers)), "prompt_length": str(cut),
                            "chunks": json.dumps(chunks), "positions": "0..length-1",
                            "recipe": spec["recipe"], "teacher": LOCK["teacher"]["revision"]})
        tmp.replace(dst)
