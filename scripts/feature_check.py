"""Audit complete-prefix vs chunked prefill on exactly the same teacher sequence."""
import json
from pathlib import Path
import argparse

import torch
from safetensors import safe_open

from common import atomic_json, read_rows, TAPS, token_hash


def compare(path_a, path_b):
    def single(path):
        (row,) = read_rows(path / "features.jsonl")
        return path / row["path"]
    with safe_open(single(path_a), framework="pt") as a, safe_open(single(path_b), framework="pt") as b:
        meta = a.metadata()
        for name in ("teacher", "input_sha256", "tap_ids", "layer_inputs", "positions", "prompt_length"):
            if meta[name] != b.metadata()[name]:
                raise ValueError(f"{name} mismatch")
        for name in ("input_ids", "loss_mask"):
            if not torch.equal(a.get_tensor(name), b.get_tensor(name)):
                raise ValueError(f"{name} mismatch")
        ids = a.get_tensor("input_ids")
        if token_hash(ids.tolist()) != meta["input_sha256"]:
            raise ValueError("invalid input hash")
        n, cut = ids.numel(), int(meta["prompt_length"])
        chunks = json.loads(b.metadata()["chunks"])
        if json.loads(meta["chunks"]) != [n] or len(chunks) < 2 or sum(chunks) != n:
            raise ValueError("expected a full replay and a multi-chunk replay")
        x, y = a.get_tensor("hidden_states"), b.get_tensor("hidden_states")
        if x.shape != y.shape or x.dtype != y.dtype or x.shape != (n, 2048*len(TAPS)):
            raise ValueError("different feature layout")
        stats = []
        for i, (a1, b1) in enumerate(zip(x.chunk(5,1), y.chunk(5,1))):
            sims, squares, biggest, mismatches = [], 0., 0., 0
            for u,v in zip(a1.split(512), b1.split(512)):
                diff = u.float() - v.float()
                squares += float(diff.square().sum())
                biggest = max(biggest, float(diff.abs().max()))
                mismatches += int((u.view(torch.int16) != v.view(torch.int16)).sum())
                sims.append(torch.nn.functional.cosine_similarity(u.float(),v.float(),dim=-1))
            cos = torch.cat(sims)
            stats.append({"tap_id":TAPS[i], "cosine_mean":float(cos.mean()),
                "cosine_min":float(cos.min()), "assistant_cosine_mean":float(cos[cut:].mean()),
                "rmse":(squares / a1.numel())**.5, "max_abs":biggest, "changed_elements":mismatches})
        return {"teacher_revision":meta["teacher"], "tokens":n, "prompt_tokens":cut,
                "ids_positions_mask_match":True, "input_sha256":meta["input_sha256"],
                "chunks":chunks, "layers":stats, "bitwise_equal":all(not s["changed_elements"] for s in stats)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("full", type=Path)
    ap.add_argument("chunked", type=Path)
    ap.add_argument("report", type=Path)
    args = ap.parse_args()
    report = compare(args.full,args.chunked)
    atomic_json(args.report, report)
    print(json.dumps(report))
