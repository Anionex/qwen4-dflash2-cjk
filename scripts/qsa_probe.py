"""Exercise the two Qwen4 QSA TileLang stores against SGLang's own Torch references."""
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time

import torch

from common import atomic_json


# python/sglang/srt/layers/attention/qsa/mqa.py at SGLang 3d4f0658.
MQA_SHA256 = "fc61a31d011690c7812be1481739d849bf03c0a0ffffaf3ac28eda1d9db187ef"
HEADS, DIM, PAGE, TOPK = 4, 128, 16, 512
ATOL, RTOL = 2e-5, 2e-5


@dataclass(frozen=True)
class Case:
    name: str
    lengths: tuple
    starts: tuple | None = None
    rows_per_request: int = 1


def packed(name, *requests):
    starts, lengths, offset = [], [], 0
    for group in requests:
        starts.extend([offset]*len(group))
        lengths.extend(group)
        offset += max(group)
    return Case(name, tuple(lengths), tuple(starts))


def cases():
    # Lengths count compressed keys. A Qwen4 key represents four original tokens.
    edges = (0, 1, 15, 16, 17, 63, 64, 65, 511, 512, 513, 527, 528, 529,
             575, 576, 577, 1023, 1024, 1025, 2047, 2048, 2049)
    return (
        Case("decode-ar-tail", (8191,)),
        Case("decode-verify4", tuple(n//4 for n in range(2050, 2054)), rows_per_request=4),
        Case("decode-verify8", tuple(n//4 for n in range(2047, 2055)), rows_per_request=8),
        Case("decode-many-pages", (edges*3)[:64]),
        # Non-aligned starts and multiple requests in the same 32-row query tile.
        packed("prefill-packed", (0, 1, 15, 16, 17), edges[:11], tuple(range(49, 70))),
        packed("prefill-4096", tuple(n//4 for n in range(1, 4097))),
        packed("prefill-32k-tail", tuple(n//4 for n in range(32731, 32766))),
    )


def valid_mask(lengths, width, *, paged):
    valid = torch.arange(width, device=lengths.device)[None, :] < lengths[:, None]
    # With k=512 the decode kernel deliberately leaves short rows uninitialized.
    return valid & (lengths[:, None] > TOPK) if paged else valid


def inputs(case, device, seed):
    rng = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.randn(shape, generator=rng).to(device=device, dtype=torch.bfloat16)

    q = rand(len(case.lengths), HEADS, DIM)
    lens = torch.tensor(case.lengths, device=device, dtype=torch.int32)
    width = max(case.lengths)
    if case.starts is not None:
        starts = torch.tensor(case.starts, device=device, dtype=torch.int32)
        k = rand(max(s+n for s, n in zip(case.starts, case.lengths)), 1, DIM)
        args = (q, k, starts, starts + lens, width)
    else:
        pages = (width + PAGE - 1)//PAGE
        width = pages*PAGE
        k = rand(pages, PAGE, 1, DIM)
        # Verification rows share one request's physical page prefix.
        tables = torch.stack([torch.randperm(pages, generator=rng)
                              for _ in range(len(case.lengths)//case.rows_per_request)])
        table = tables.repeat_interleave(case.rows_per_request, 0).to(device=device, dtype=torch.int32)
        args = (q, k, table, lens, width)
    return args, valid_mask(lens, width, paged=case.starts is None)


def compare(reference, invoke, mask, repeats):
    """Inspect initialized fp32 cells only. Repeats must be bit-for-bit identical."""
    expected = reference[mask]
    if not expected.numel() or not torch.isfinite(expected).all():
        raise ValueError("reference has no valid scores or contains non-finite scores")
    baseline = None
    max_error, invalid, unstable = 0.0, 0, 0
    first = None
    for run in range(repeats):
        actual = invoke()
        if actual.shape != mask.shape or actual.dtype != torch.float32:
            raise ValueError("wrong shape or dtype for QSA logits")
        values = actual[mask]
        finite = torch.isfinite(values)
        error = (values-expected).abs()
        max_error = max(max_error, error.masked_fill(~finite, 0).max().item())
        bad = ~finite | (error > ATOL + RTOL*expected.abs())
        bits = values.view(torch.int32)
        if baseline is None:
            baseline = bits.clone()
        drift = bits != baseline
        invalid += int(bad.sum())
        unstable += int(drift.sum())
        if first is None and (invalid or unstable):
            i = int(torch.nonzero(bad | drift)[0, 0])
            row, column = mask.nonzero()[i].tolist()
            first = dict(run=run, row=row, column=column, expected=float(expected[i]),
                         actual=float(values[i]) if finite[i] else "nonfinite")
    return dict(passed=invalid == unstable == 0, valid_positions=expected.numel(),
                max_finite_abs_error=max_error, reference_mismatches=invalid,
                bitwise_repeat_mismatches=unstable, first_mismatch=first,
                first_valid_values_sha256=hashlib.sha256(baseline.cpu().numpy().tobytes()).hexdigest())


@torch.inference_mode()
def run_case(mqa, case, device, seed, repeats):
    start = time.perf_counter()
    args, mask = inputs(case, device, seed)
    q, k, table, bounds, width = args
    if case.starts is None:
        reference = mqa.torch_qsa_mqa_decode(*args)
        def invoke():
            return mqa.tilelang_qsa_mqa_decode(*args, min_scored_len=TOPK,
                                                rows_per_request=case.rows_per_request,
                                                num_query_heads=HEADS)
        launch = dict(ctas_per_row=mqa._decode_ctas_per_row(len(q), q.device),
                      rows_per_request=case.rows_per_request, min_scored_len=TOPK)
    else:
        # Bound the memory of Torch's [queries, keys, heads] temporary.
        reference = torch.cat([mqa.torch_qsa_mqa_prefill_relative(
            q[i:i+128], k, table[i:i+128], bounds[i:i+128], width) for i in range(0, len(q), 128)])
        def invoke():
            return mqa.tilelang_qsa_mqa_prefill_relative(*args)
        block_q = 128//HEADS
        launch = dict(key_splits=mqa._prefill_key_splits((len(q)+block_q-1)//block_q, width, 64, q.device),
                      packed_requests=len(set(case.starts)))
    result = compare(reference, invoke, mask, repeats)
    return dict(name=case.name, seed=seed, rows=len(q), width=width,
                checked_rows=int(mask.any(dim=1).sum()), launch=launch,
                wall_seconds_including_jit=time.perf_counter()-start, **result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--repeats", type=int, default=5)
    a = p.parse_args()
    if a.repeats < 2:
        p.error("at least two repetitions are required")
    if a.out.exists():
        raise FileExistsError(a.out)
    if not torch.cuda.is_available() or torch.version.hip or not torch.cuda.is_bf16_supported():
        raise RuntimeError("requires a BF16-capable CUDA GPU")
    from sglang.srt.layers.attention.qsa import mqa
    source = hashlib.sha256(Path(mqa.__file__).read_bytes()).hexdigest()
    if source != MQA_SHA256 or not mqa.HAS_TILELANG:
        raise RuntimeError(f"expected the pinned TileLang MQA implementation, got {source}")
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda", torch.cuda.current_device())
    report = dict(passed=False, completed=False, torch=str(torch.__version__),
                  tilelang=str(mqa.tilelang.__version__), cuda=torch.version.cuda,
                  gpu=torch.cuda.get_device_name(device), compute=torch.cuda.get_device_capability(device),
                  mqa_sha256=source, repeats=a.repeats, seed=a.seed, atol=ATOL, rtol=RTOL,
                  dtype="bfloat16", heads=HEADS, head_dim=DIM, compressed_page_size=PAGE, cases=[])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(a.out, report)
    torch.cuda.reset_peak_memory_stats(device)
    for i, case in enumerate(cases()):
        result = run_case(mqa, case, device, a.seed+i, a.repeats)
        report["cases"].append(result)
        report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        atomic_json(a.out, report)
        print(json.dumps(result, allow_nan=False), flush=True)
    report.update(completed=True, passed=all(r["passed"] for r in report["cases"]))
    atomic_json(a.out, report)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
