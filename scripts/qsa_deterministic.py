"""Isolated QSA stable-sort diagnostic. See docs/qsa-deterministic.md."""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import textwrap

import torch

import patch_dmtp
import patch_marlin
import patch_qsa
from common import atomic_json


ENGINE = "3d4f0658d19e0db14c20b03f120ba74be814f361"
SRT = Path("python/sglang/srt")
KERNEL = SRT / "layers/attention/qsa/kernel.py"
BEFORE = "b01ec6d172bf76022e9bd35c662e2551c434ad9f691304904b3e6912a3a295e9"
AFTER = "73fd5e72f95f8fd448ecc2b8ef7b23b5f2c20ab8bfb42dabc21f309658899a44"
RECEIPT = "qsa-deterministic.json"
DEFAULT = Path("src/sglang-determ")


def stable_topk(logits, starts, lengths, topk):
    # Diagnostic only. Move each valid slice to the left so that even a valid
    # -inf precedes padding. Only static shapes control Python branches.
    rows, width = logits.shape
    result = torch.full((rows, topk), -1, dtype=torch.int32, device=logits.device)
    take = min(width, topk)
    if not rows or not take:
        return result
    cols = torch.arange(width, device=logits.device, dtype=torch.long)[None, :]
    # Limit sort/gather temporaries to 2**20 elements each (or one very wide row).
    tile = max(1, (1 << 20) // width)
    for first in range(0, rows, tile):
        piece = slice(first, first + tile)
        start = starts[piece].reshape(-1, 1)
        count = lengths[piece].reshape(-1, 1)
        index = (cols + start).clamp_(0, width - 1)
        scores = logits[piece].gather(1, index)
        scores.masked_fill_(cols >= count, -float("inf"))
        order = torch.argsort(scores, dim=1, descending=True, stable=True)
        best = order[:, :take].to(torch.int32)
        best.masked_fill_(cols[:, :take] >= count, -1)
        result[piece, :take].copy_(best)
        del index, scores, order, best
    return result


def rewrite(raw):
    if hashlib.sha256(raw).hexdigest() != BEFORE:
        raise ValueError("unexpected upstream QSA kernel")
    start = raw.index(b"            from flashinfer import TopKTieBreak, top_k_ragged_transform")
    stop = raw.index(b"        if topk == 512:", start)
    # Embed just the body. The deployed worker needs no import hook or script path.
    body = textwrap.dedent(inspect.getsource(stable_topk).split("\n", 1)[1])
    data = raw[:start] + textwrap.indent(body, " " * 12).encode() + raw[stop:]
    compile(data, str(KERNEL), "exec")
    actual = hashlib.sha256(data).hexdigest()
    if actual != AFTER:
        raise ValueError(f"unexpected diagnostic kernel sha256={actual}")
    return data


def identify(root, expected):
    patch_dmtp.verify(root)
    patch_qsa.verify(root)
    dmtp, qsa = patch_dmtp.manifest(), patch_qsa.manifest()
    if dmtp["engine"] != ENGINE or qsa["engine"] != ENGINE:
        raise ValueError("unexpected SGLang revision")
    path = root/KERNEL
    if path.is_symlink() or patch_qsa.sha(path) != expected:
        raise ValueError(f"unexpected QSA kernel in {root}")
    return dict(format="qsa-stable-sort-diagnostic/v1", engine=ENGINE,
                dmtp_patch_sha256=dmtp["patch_sha256"], qsa_patch_sha256=qsa["patch_sha256"],
                marlin_sha256=patch_marlin.stamp(root/SRT/patch_marlin.RELATIVE),
                path=str(KERNEL), before=BEFORE, after=AFTER)


def verify(root):
    receipt = identify(root, AFTER)
    if json.loads((root/RECEIPT).read_bytes()) != receipt:
        raise ValueError("diagnostic receipt changed")
    return receipt


def prepare(source, root):
    if root.exists() or root.is_symlink() or root.resolve().is_relative_to(source.resolve()):
        raise ValueError("expected a fresh directory outside the source tree")
    receipt = identify(source, BEFORE)
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp)/"engine"
        shutil.copytree(source/"python", stage/"python", symlinks=True,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        # Never follow a symlink from the copied kernel path back to the source.
        if not (stage/KERNEL).resolve().is_relative_to(stage.resolve()):
            raise ValueError("kernel escapes the copied engine")
        (stage/KERNEL).write_bytes(rewrite((stage/KERNEL).read_bytes()))
        atomic_json(stage/RECEIPT, receipt)
        verify(stage)
        identify(source, BEFORE)
        stage.rename(root)
    return verify(root)


def fixture(rows, width, topk, variant):
    """Repeat up to eight distinct rows so a large CUDA case has a small CPU oracle."""
    n = min(8, rows)
    if not n or rows % n:
        raise ValueError("fixture needs 1–8 rows or a multiple of 8")
    base = torch.arange(width)[None, :]
    offset = torch.arange(n)[:, None]
    logits = ((base * (3 + variant) + offset) % 17).float()
    starts = ((torch.arange(n) * 5 + variant) % (min(11, width) + 1)).int()
    sizes = torch.tensor([0, 1, 2, topk - 1, topk, topk + 1, width, width])[:n]
    sizes = sizes.roll(variant)
    if n == 1:
        sizes[0] = width - variant
    ends = (starts + sizes).clamp_max(width).int()
    logits.masked_fill_((base < starts[:, None]) | (base >= ends[:, None]), float("nan"))
    if n == 8:
        logits[6, starts[6]:ends[6]] = 1.0
        logits[7, starts[7]:ends[7]] = -float("inf")
    expected = torch.full((n, topk), -1, dtype=torch.int32)
    for row, (a, b) in enumerate(zip(starts.tolist(), ends.tolist())):
        scores = logits[row, a:b].tolist()
        order = sorted(range(b - a), key=lambda i: (-scores[i], i))[:topk]
        expected[row, :len(order)] = torch.tensor(order, dtype=torch.int32)
    return tuple(t.repeat((rows // n,) + (1,) * (t.ndim - 1))
                 for t in (logits, starts, ends, expected))


def graph_case(fn, rows, width, topk):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        inputs = [t.cuda() for t in fixture(rows, width, topk, 0)[:3]]
        for _ in range(3):
            fn(*inputs, topk)
        stream.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = fn(*inputs, topk)
        trials = []
        for variant in (0, 1, 0):
            *data, expected = fixture(rows, width, topk, variant)
            for dst, src in zip(inputs, data):
                dst.copy_(src)
            graph.replay()
            cpu = actual.cpu()
            if cpu.dtype != torch.int32 or not torch.equal(cpu, expected):
                raise ValueError(f"CUDA graph top-k mismatch for {rows, width, topk, variant}")
            trials.append(hashlib.sha256(cpu.numpy().tobytes()).hexdigest())
        if width and trials[0] == trials[1]:
            raise ValueError("the changed replay did not exercise new outputs")
        return dict(rows=rows, width=width, k=topk, replay_sha256=trials,
                    peak_extra_allocated_bytes=torch.cuda.max_memory_allocated() - base)


def graph_probe(root):
    receipt = verify(root)
    if not torch.cuda.is_available() or torch.version.hip:
        raise RuntimeError("a real NVIDIA CUDA device is required")
    from sglang.srt.batch_invariant_ops import set_batch_invariant_mode
    from sglang.srt.layers.attention.qsa import kernel
    if Path(kernel.__file__).resolve() != (root/KERNEL).resolve():
        raise ValueError("imported a different QSA engine")
    with set_batch_invariant_mode():
        if not kernel.is_batch_invariant_mode_enabled() or kernel.is_hip() or kernel._is_npu:
            raise ValueError("wrong QSA dispatch path")
        cases = [graph_case(kernel.qsa_fast_topk, rows, width, 512) for rows, width in
                 ((8, 0), (8, 7), (1, 8192), (8, 8192), (4096, 8192))]
    return dict(receipt=receipt, torch=str(torch.__version__), cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(), compute=list(torch.cuda.get_device_capability()),
                cases=cases)


def run_bench(root, argv):
    import bench
    args = bench.args_for(argv)
    config = bench.load(args.server)
    if args.split != "validation" or args.phase != "greedy" or args.freeze:
        raise ValueError("diagnostic runs require greedy validation")
    if config.get("enable_deterministic_inference") is not True or config.get("disable_cuda_graph"):
        raise ValueError("request deterministic inference and CUDA graphs")
    receipt = verify(root)
    sources, inspect_engine = bench.engine_sources, bench.inspect_engine

    def checked_sources(package, **kwargs):
        if Path(package.__file__).resolve() != (root/"python/sglang/__init__.py").resolve():
            raise ValueError("imported a different SGLang package")
        ledger = sources(package, require_dmtp=True, require_qsa=True)
        return ledger | {str(KERNEL.relative_to(SRT)): verify(root)["after"]}

    def checked_engine(*params):
        resolved, width = inspect_engine(*params)
        if resolved.get("disable_cuda_graph") is not False:
            raise ValueError("engine did not retain CUDA graphs")
        return resolved, width

    # Keep the original validators, add provenance to each manifest in this
    # process, and leave bench.py and all other engines untouched.
    saved = sys.argv
    try:
        (args.out/args.mode).mkdir(parents=True, exist_ok=True)
        atomic_json(args.out/args.mode/RECEIPT, receipt)
        bench.engine_sources, bench.inspect_engine = checked_sources, checked_engine
        sys.argv = ["bench.py", *argv]
        bench.main()
    finally:
        sys.argv = saved
        bench.engine_sources, bench.inspect_engine = sources, inspect_engine


def main():
    if sys.argv[1:2] == ["bench"]:
        return run_bench(Path(os.environ.get("SGLANG_SRC", DEFAULT)), sys.argv[2:])
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for name in ("prepare", "verify", "graph"):
        command = sub.add_parser(name)
        command.add_argument("--root", type=Path, default=DEFAULT)
        if name == "prepare":
            command.add_argument("--source", type=Path, default=Path("src/sglang-eval"))
        if name == "graph":
            command.add_argument("--out", type=Path, required=True)
    sub.add_parser("bench", help="pass bench.py arguments for deterministic greedy validation")
    a = p.parse_args()
    if a.action == "prepare":
        result = prepare(a.source, a.root)
    elif a.action == "verify":
        result = verify(a.root)
    else:
        result = graph_probe(a.root)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(a.out, result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
