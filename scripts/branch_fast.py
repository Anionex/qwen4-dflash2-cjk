"""Fused eight-row tree benchmark. Same arguments as branch_tree_bench.py.

Pass --self-test alone to check the CUDA kernels without loading any weights.
The experiment also performs this check before it captures the model graphs.
"""
import argparse
from functools import cache, partial
from pathlib import Path
from unittest.mock import patch

import torch

import bench
import branch_engine as engine
import branch_tree as tree
import branch_tree_bench as launcher
from branch_runtime import WIDTH, require


@cache
def kernels():
    import branch_kernels
    return branch_kernels


class FastTree(tree.Tree):
    def _layout(self):
        kernels().layout[(WIDTH,)](self.depth, self.lane, self.paths, self.parents, self.child,
                                    self.sibling, self.trigrams, self.conv, num_warps=1)

    def visible(self, prefix):
        kernels().visible[(WIDTH, 9)](prefix, self.depth, self.paths, self.slots,
                                      BLOCK=256, num_warps=4)
        return self.slots


class FastSession(engine.Session):
    def record(self, result):
        if not self.active:
            return
        require(self.committed and self.appended and self.steps < tree.BUDGET,
                "incomplete fast tree commit")
        t = self.tree
        kernels().record[(1,)](result.accept_lens, self.prefix, result.new_seq_lens,
                               self.choice.endpoint, self.choice.depth, t.depth, t.lane, t.parents,
                               t.actual_parents, self.log[self.steps], num_warps=1)
        self.steps += 1


class MoveKV:
    """One launch across the 20 dense target tensors, with no global scratch."""
    def __init__(self):
        self.buffers = None

    def __call__(self, buffers, locs, choice):
        if self.buffers is None:
            require(len(buffers) == 20 and all(b.shape[1:] == (2, 256) and b.is_contiguous()
                    and b.dtype == torch.bfloat16 and b.device == locs.device for b in buffers),
                    "expected 20 dense BF16 target KV buffers")
            self.buffers = buffers
            self.pointers = torch.tensor([b.data_ptr() for b in buffers], dtype=torch.long, device=locs.device)
        require(buffers is self.buffers and locs.numel() == WIDTH and locs.is_contiguous(),
                "KV pool changed or unexpected row stride")
        kernels().compact[(20, 4)](self.pointers, locs, choice.path, choice.depth, BLOCK=128, num_warps=4)


def choose(t, nodes, target, prefix, endpoint, path, buffers):
    require(nodes.numel() == target.numel() == WIDTH and nodes.is_contiguous()
            and target.is_contiguous() and prefix.numel() == 1, "unexpected verification tensor stride")
    accepted, length, bonus, tokens, after = buffers
    kernels().choose[(1,)](nodes, target, prefix, t.parents, t.depth, t.paths, endpoint, path,
                           accepted, tokens, bonus, length, after, num_warps=1)
    return tree.Choice(endpoint, path, accepted, tokens, bonus)


def add_fast_accept(worker, module, ctx):
    from sglang.kernels.ops.speculative.row_argmax import _medium_row_argmax
    ordinary = worker._accept_block
    endpoint, path = ctx.tree.nodes.new_empty(1), ctx.tree.nodes.new_empty(WIDTH)

    def accept(**kw):
        if not ctx.active:
            return ordinary(**kw)
        require(kw["bs"] == 1 and kw.get("sparse_support") is None
                and kw.get("cutoff_verify_lens") is None and ctx.locations is not None,
                "expected full-width greedy tree verification")
        target = kw.get("target_predict")
        if target is None:
            logits = kw["next_token_logits"]
            target = (_medium_row_argmax(logits) if logits.ndim == 2 and logits.stride(1) == 1
                      else logits.argmax(-1))
        # Use the native two-slot ring so scheduler overlap never reads the
        # next round's tokens, accepted lengths, bonus or sequence lengths.
        buffers = worker._next_accept_bonus_buffers(1)
        ctx.choice = choose(ctx.tree, kw["candidates"], target, kw["prefix_lens"], endpoint, path, buffers)
        accepted, length, bonus, tokens, after = buffers
        return module.BlockAccept(tokens=tokens, num_correct_drafts=accepted, accept_lens=length,
                                  bonus_tokens=bonus, new_seq_lens=after, cap_trim_lens=None)

    worker._accept_block = accept


def self_test(device):
    """Check the exact installed Triton build before using it on live KV."""
    from sglang.kernels.ops.speculative.row_argmax import _medium_row_argmax
    generator = torch.Generator(device=device).manual_seed(114)
    dense = torch.randn(8, 248320, generator=generator, device=device)
    dense[0, :2] = 100.
    dense[1, 1000:1002] = float("nan")
    require(torch.equal(dense.argmax(-1), _medium_row_argmax(dense)), "fast row argmax mismatch")
    ref, fast = tree.Tree(device), FastTree(device)
    ids = torch.arange(7*16, device=device).view(1, 7, 16)
    scores = torch.zeros(1, 7, 16, 16, device=device)
    token = torch.tensor([999], device=device)
    endpoint = token.new_empty(1)
    path = token.new_empty(WIDTH)
    buf = (token.new_empty(1, dtype=torch.int32), token.new_empty(1, dtype=torch.int32),
           token.new_empty(1), token.new_empty((1, WIDTH)), token.new_empty(1))
    slots = torch.tensor([4, 13, 11, 7, 2, 9, 10, 15], device=device)
    old = torch.arange(20*16*512, device=device).remainder(113).view(20, 16, 2, 256).bfloat16()
    data, expected = old.clone(), old.clone()
    buffers = list(data.unbind())
    move = MoveKV()
    for trial in range(5):
        if trial:
            scores.normal_(generator=generator).mul_(4.)
        nodes = torch.cat((token, ref.propose(ids, scores)))
        require(torch.equal(nodes[1:], fast.propose(ids, scores)), "proposal mismatch")
        prefix = token.new_tensor([1+trial*479])
        ref.visible(prefix)
        fast.visible(prefix)
        for field in ("depth", "lane", "parents", "paths", "child", "sibling", "conv", "trigrams", "slots"):
            require(torch.equal(getattr(ref, field), getattr(fast, field)), f"tree {field} mismatch")
        fast.actual_parents.copy_(fast.parents[None])
        for row in range(WIDTH):
            d = int(ref.depth[row].item())
            seq = ref.paths[row, :d+1]
            target = torch.full_like(nodes, 1000)
            target[seq[:-1]] = nodes[seq[1:]]
            gold = ref.choose(nodes, target)
            actual = choose(fast, nodes, target, prefix, endpoint, path, buf)
            require(all(torch.equal(x, y) for x, y in zip(gold, actual))
                    and int(buf[1].item()) == d+1 and int(buf[-1].item()) == int(prefix.item())+d+1,
                    "fast acceptance mismatch")
            data.copy_(old)
            expected.copy_(old)
            move(buffers, slots, actual)
            tree.compact(expected.unbind(), slots, gold)
            require(torch.equal(data, expected), "in-place KV move mismatch")
            log = token.new_empty(10)
            kernels().record[(1,)](buf[1], prefix, buf[-1], endpoint, actual.depth, fast.depth, fast.lane,
                                   fast.parents, fast.actual_parents, log, num_warps=1)
            main = int(ref.depth[ref.lane == 0].max().item())
            require(log.tolist() == [d+1, int(prefix.item()), int(ref.lane[row].item()), row, main,
                                     int(ref.depth.max().item()), 7-main, 1, 1, d], "fast trace mismatch")


def scheduler(policy, *args, **kwargs):
    original = engine.install_worker

    def install(worker, module, policy, steps):
        self_test(worker.device)
        engine.Tree, engine.Session, engine.compact = FastTree, FastSession, MoveKV()
        ctx = original(worker, module, policy, steps)
        add_fast_accept(worker, module, ctx)
        return ctx

    engine.install_worker = install
    return engine.tree_scheduler(policy, *args, **kwargs)


def engine_class(base, policy):
    class FastEngine(base):
        run_scheduler_process_func = staticmethod(partial(scheduler, policy))
    return FastEngine


def main(argv=None):
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument("--self-test", action="store_true")
    options, rest = p.parse_known_args(argv)
    if options.self_test:
        require(not rest, "--self-test runs alone")
        self_test("cuda")
        print("CUDA tree kernels matched the PyTorch reference on 40 paths.", flush=True)
        return
    native = bench.engine_sources

    def sources(module, **kw):
        base = native(module, **kw)
        argmax = Path(module.__file__).resolve().parent/"kernels/ops/speculative/row_argmax.py"
        for f in (Path(__file__), Path(__file__).with_name("branch_kernels.py"), argmax):
            base["tree/"+f.name] = bench.sha(f)
        return base

    with (patch.object(engine, "engine_class", engine_class),
          patch.object(bench, "engine_sources", sources)):
        launcher.main(rest)


if __name__ == "__main__":
    main()
