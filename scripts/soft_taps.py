"""Full-prefix DFlash2 capture of the terminal HC mix, before the teacher LM head."""
import hashlib
import json
import os
from pathlib import Path

from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file
import torch
from torch.nn.functional import linear

from common import LOCK, atomic_json, token_hash
import tap_writer

TENSOR = "target_last_hidden_states"
POSITIONS = "P-1..L-2"
WIDTH, VOCAB = 2048, 248320


class IncompleteHead(RuntimeError):
    """A missing or damaged sidecar requires another complete replay."""


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def tensor_sha(x):
    return hashlib.sha256(x.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest()


def recipe_fields(bindings):
    return dict(tensor=TENSOR, positions=POSITIONS, dtype="BF16", width=WIDTH,
                signal="terminal HC mix before the native LM head", full_prefix=True,
                writer_sha256=sha(__file__), bindings_sha256=sha(bindings))


def check_head(root, key, cut, length, recipe):
    path = root/f"{key}.head.safetensors"
    try:
        with safe_open(path, framework="pt", device="cpu") as f:
            m = f.metadata() or {}
            if (set(f.keys()) != {TENSOR} or m.get("input_sha256") != key
                    or m.get("teacher") != LOCK["teacher"]["revision"] or m.get("recipe") != recipe
                    or m.get("prompt_length") != str(cut) or m.get("positions") != POSITIONS):
                raise IncompleteHead("wrong soft-target metadata")
            x = f.get_tensor(TENSOR)
            if (x.dtype != torch.bfloat16 or x.shape != (length-cut, WIDTH)
                    or not torch.isfinite(x).all() or m.get("tensor_sha256") != tensor_sha(x)):
                raise IncompleteHead("invalid soft-target tensor or checksum")
        return dict(head_path=f"{root.name}/{path.name}", head_sha256=sha(path))
    except (OSError, SafetensorError) as exc:
        raise IncompleteHead(f"unreadable soft-target sidecar {key}") from exc


def store_batch(root, layers, ids, positions, batch, taps, final):
    root = Path(root)
    active = root/"active.json"
    if not batch.forward_mode.is_extend() or not active.exists():
        return
    plan = json.loads(active.read_bytes())
    lengths = batch.extend_seq_lens_cpu
    if not lengths or any(batch.extend_prefix_lens_cpu) or len(batch.extend_prefix_lens_cpu) != len(lengths):
        raise RuntimeError("soft targets require full, uncached prefixes")
    n = sum(lengths)
    if (final.ndim != 2 or final.shape[0] < n or final.shape[1] != WIDTH
            or final.dtype != torch.bfloat16):
        raise RuntimeError("unexpected terminal HC mix")
    tokens, start, records = ids[:n].long().cpu().tolist(), 0, {}
    for length in lengths:
        key = token_hash(tokens[start:start+length])
        spec = plan.get(key)
        if (not spec or key in records or spec["chunk_size"] != -1 or spec["length"] != length
                or not 0 < spec["cut"] < length):
            raise RuntimeError("partial, repeated or unplanned soft-target sequence")
        cut = spec["cut"]
        # Hidden state i predicts token i+1. Exclude the prediction beyond the reply.
        x = final[start+cut-1:start+length-1].contiguous().cpu()
        if not torch.isfinite(x).all():
            raise RuntimeError("non-finite teacher head input")
        records[key] = (x, dict(input_sha256=key, teacher=LOCK["teacher"]["revision"],
                                recipe=spec["recipe"], prompt_length=str(cut), positions=POSITIONS,
                                tensor_sha256=tensor_sha(x)))
        start += length
    # The original writer independently checks all five taps, token hashes and positions.
    tap_writer.store_batch(root, layers, ids, positions, batch, taps)
    for key, (x, metadata) in records.items():
        dest = root/f"{key}.head.safetensors"
        tmp = dest.with_suffix(f".{os.getpid()}.tmp")
        try:
            save_file({TENSOR: x}, tmp, metadata=metadata)
            tmp.replace(dest)
        finally:
            tmp.unlink(missing_ok=True)


def native_logits(processor, head, batch, hidden):
    from sglang.srt.layers.logits_processor import LogitsMetadata
    return processor._get_logits(hidden, head, LogitsMetadata.from_forward_batch(batch),
                                 use_logits_buffer=False)


def compare_logits(native, projected):
    if native.shape != projected.shape or native.ndim != 2 or native.shape[1] != VOCAB:
        raise RuntimeError("unexpected teacher logit shape")
    native, projected = native.float(), projected.float()
    if not torch.isfinite(native).all() or not torch.isfinite(projected).all():
        raise RuntimeError("non-finite teacher logits")
    delta = (native-projected).abs()
    result = dict(rows=native.shape[0], vocabulary=VOCAB, max_abs_diff=delta.max().item(),
                  mean_abs_diff=delta.mean().item(), native_sha256=tensor_sha(native),
                  projected_sha256=tensor_sha(projected), argmax_ids=native.argmax(-1).tolist(),
                  topk_equal=torch.equal(native.topk(min(VOCAB, 16)).indices,
                                         projected.topk(min(VOCAB, 16)).indices))
    if result["max_abs_diff"] != 0 or not result["topk_equal"]:
        raise RuntimeError(f"teacher projection disagrees with SGLang: {result}")
    return result


@torch.no_grad()
def verify_canary(root, output, processor, head, batch):
    """Observe one real short prefill before sampling. Never project a training sequence here."""
    root = Path(root)
    active = root/"active.json"
    if not active.exists():
        return
    plan = json.loads(active.read_bytes())
    if len(plan) != 1:
        return
    key, spec = next(iter(plan.items()))
    request = spec.get("projection")
    if request is None:
        return
    cut, length = spec["cut"], spec["length"]
    if (not 0 < cut < length <= 256 or list(batch.extend_seq_lens_cpu) != [length]
            or processor.logit_scale not in (None, 1.0) or processor.final_logit_softcapping is not None
            or processor.use_fp32_lm_head or processor.use_fp32_lm_head_output):
        raise RuntimeError("unexpected canary layout, logit transform or LM head precision")
    live, weight = output.last_hidden_states, head.weight
    if (live is None or live.ndim != 2 or live.shape[0] < length or live.shape[1] != WIDTH
            or live.dtype != torch.bfloat16 or weight.shape != (VOCAB, WIDTH)
            or weight.dtype != torch.bfloat16):
        raise RuntimeError("missing SGLang full hidden states or wrong head layout")
    # Bound CPU staging to 64 MiB. The worker never installs a second vocabulary table on GPU.
    with safe_open(request["bindings"], framework="pt", device="cpu") as f:
        frozen = f.get_tensor("lm_head")
        if (f.metadata()["revision"] != LOCK["teacher"]["revision"]
                or frozen.dtype != weight.dtype or frozen.shape != weight.shape
                or any(not torch.equal(a.cpu().view(torch.int16), b.view(torch.int16))
                       for a, b in zip(weight.split(16384), frozen.split(16384)))):
            raise RuntimeError("live teacher LM head differs from the frozen binding")
    check_head(root, key, cut, length, spec["recipe"])
    with safe_open(root/f"{key}.head.safetensors", framework="pt", device="cpu") as f:
        saved = f.get_tensor(TENSOR).to(live.device)
    aligned = live[cut-1:length-1]
    if not torch.equal(aligned.view(torch.int16), saved.view(torch.int16)):
        raise RuntimeError("saved teacher positions diverge from SGLang head inputs")
    # No input logprobs were requested, so the real forward only scored the last token.
    # Reuse the actual processor and a fresh output buffer for all supervised positions.
    following = compare_logits(output.next_token_logits, linear(live[length-1:length], weight))
    assistant = compare_logits(native_logits(processor, head, batch, aligned), linear(saved, weight))
    atomic_json(request["report"], dict(input_sha256=key, positions=POSITIONS, recipe=spec["recipe"],
                prompt_length=cut, length=length, binding_bitwise_equal=True, states_bitwise_equal=True,
                logit_scale=processor.logit_scale, softcap=processor.final_logit_softcapping,
                assistant=assistant, actual_next_token=following))
