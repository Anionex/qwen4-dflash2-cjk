"""Evaluate the straight-line Triton indexing expressions with CPU tensors.

This catches wrong path arithmetic and masked addresses. Only the separate
CUDA canary checks code generation and the cross-warp barrier.
"""
from itertools import product
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import patch

import torch

SCRIPTS = Path(__file__).resolve().parents[1]/"scripts"
sys.path.insert(0, str(SCRIPTS))
import branch_tree as bt


class Pointer:
    def __init__(self, data, index=0):
        self.data, self.index = data, index

    def __add__(self, offset):
        return Pointer(self.data, self.index + offset)

    def __sub__(self, offset):
        return self + (-offset)


def address(ptr, mask):
    idx = torch.as_tensor(ptr.index).long()
    valid = torch.broadcast_to(torch.as_tensor(mask), idx.shape)
    if (((idx < 0) | (idx >= ptr.data.numel())) & valid).any():
        raise AssertionError("unmasked out-of-bounds address")
    return torch.where(valid, idx, 0), valid


def load(ptr, mask=True, other=0):
    if isinstance(ptr.data, list):
        return Obj(to=lambda dtype: Pointer(ptr.data[ptr.index]))
    idx, valid = address(ptr, mask)
    return torch.where(valid, ptr.data.view(-1)[idx], other)


def store(ptr, value, mask=True):
    idx, valid = address(ptr, mask)
    values = torch.broadcast_to(torch.as_tensor(value), idx.shape)
    ptr.data.view(-1)[idx[valid]] = values[valid].to(ptr.data.dtype)


class KernelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tl = Obj(constexpr=object(), int32=torch.int32, int64=torch.int64, bfloat16=torch.bfloat16,
                     arange=torch.arange, load=load, store=store, sum=torch.sum, min=torch.amin,
                     max=torch.amax, where=torch.where, pointer_type=lambda dtype: dtype,
                     debug_barrier=lambda: None)
        fake = Obj(jit=lambda f: f, language=cls.tl)
        with patch.dict(sys.modules, {"triton": fake, "triton.language": cls.tl}):
            cls.ops = runpy.run_path(str(SCRIPTS/"branch_kernels.py"))

    def launch(self, name, grid, *args, **kw):
        for ids in product(*(range(n) for n in grid)):
            self.tl.program_id = ids.__getitem__
            self.ops[name](*(Pointer(a) for a in args), **kw)

    def test_expressions_match_reference_with_tied_and_conditional_lattices(self):
        rng = torch.Generator().manual_seed(54)
        ref = bt.Tree("cpu")
        ids = torch.arange(112).reshape(1, 7, 16)
        edges = torch.zeros(1, 7, 16, 16)
        for trial in range(3):
            if trial:
                edges.normal_(generator=rng).mul_(4.)
            tokens = torch.cat((torch.tensor([99]), ref.propose(ids, edges)))
            fields = (ref.paths, ref.parents, ref.child, ref.sibling, ref.trigrams, ref.conv)
            out = [torch.full_like(a, -100) for a in fields]
            self.launch("layout", (8,), ref.depth, ref.lane, *out)
            for expected, actual in zip(fields, out):
                torch.testing.assert_close(expected, actual)
            prefix = torch.tensor([1+trial*1000])
            slots = torch.full_like(ref.slots, -100)
            self.launch("visible", (8, 9), prefix, ref.depth, ref.paths, slots, BLOCK=256)
            torch.testing.assert_close(slots, ref.visible(prefix))
            for row in range(8):
                path = ref.paths[row, :int(ref.depth[row])+1]
                target = torch.full_like(tokens, 222)
                target[path[:-1]] = tokens[path[1:]]
                expected = ref.choose(tokens, target)
                got = bt.Choice(*(torch.empty_like(v) for v in expected))
                n, after = torch.empty(1, dtype=torch.int32), torch.empty(1, dtype=torch.long)
                self.launch("choose", (1,), tokens, target, prefix, ref.parents, ref.depth,
                            ref.paths, *got, n, after)
                self.assertEqual(int(n), len(path))
                self.assertEqual(int(after), int(prefix)+len(path))
                for a, b in zip(got, expected):
                    torch.testing.assert_close(a, b)
                kv = torch.arange(17*512).remainder(113).reshape(17, 2, 256).bfloat16()
                locs = torch.tensor([1, 16, 3, 12, 11, 9, 7, 4])
                stock = kv.clone()
                self.launch("compact", (1, 4), [kv], locs, got.path, got.depth, BLOCK=128)
                bt.compact([stock], locs, expected)
                torch.testing.assert_close(kv, stock)
                actual = ref.parents.clone().int()
                actual[2] += row % 2
                log = torch.empty(10, dtype=torch.long)
                self.launch("record", (1,), n, prefix, after, got.endpoint, got.depth, ref.depth,
                            ref.lane, ref.parents, actual, log)
                main = int(ref.depth[ref.lane == 0].max())
                self.assertEqual(log.tolist(), [len(path), int(prefix), int(ref.lane[row]), row,
                                                 main, int(ref.depth.max()), 7-main, 1-row%2, 1, len(path)-1])


if __name__ == "__main__":
    unittest.main()
