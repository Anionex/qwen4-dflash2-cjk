"""Exercise the page packer's actual address expressions on CPU."""
from itertools import product
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import patch

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from test_branch_fast import Pointer, load, store
from branch_tree import Tree


def where(mask, a, b):
    if isinstance(a, Pointer) and isinstance(b, Pointer):
        return mask, a, b
    return torch.where(mask, a, b)


def read(ptr, mask=True, other=0):
    if isinstance(ptr, tuple):
        history, old, new = ptr
        return torch.where(history, load(old, mask & history, other), load(new, mask & ~history, other))
    return load(ptr, mask, other)


class PageTests(unittest.TestCase):
    def test_shared_prefix_and_per_node_tail_bytes(self):
        tl = Obj(constexpr=object(), int32=torch.int32, int64=torch.int64, arange=torch.arange,
                 minimum=lambda x, y: torch.as_tensor(min(int(x), int(y))),
                 maximum=lambda x, y: torch.as_tensor(max(int(x), int(y))),
                 load=read, store=store, where=where)
        with patch.dict(sys.modules, {"triton": Obj(jit=lambda f: f, language=tl), "triton.language": tl}):
            op = runpy.run_path(str(HERE.parent/"scripts/branch_pages_kernel.py"))["pack"]
        rng = torch.Generator().manual_seed(511)
        mapping = torch.stack([torch.randperm(2048, generator=rng)+1 for _ in range(3)]).int()
        tree = Tree("cpu")
        ids = torch.arange(112).reshape(1, 7, 16)
        scores = torch.zeros(1, 7, 16, 16)
        stores = torch.randn((2, 2049, 512), generator=rng).bfloat16()
        # Graphics runners may hand the backend noncontiguous QKV row views.
        fresh = torch.randn((2, 8, 1536), generator=rng).bfloat16()
        for i, p in enumerate((1, 57, 63, 64, 65, 511, 2040)):
            if i % 3 == 0:
                scores.zero_()
            elif i % 3 == 1:
                scores.normal_(generator=rng).mul_(3.)
            else:
                scores.zero_()
                scores[..., 0] = 100.
            tree.propose(ids, scores)
            req = torch.full((8,), 1+i%2, dtype=torch.int32)
            locs = mapping[req[0], p:p+8].long()
            lens = torch.arange(p+1, p+9, dtype=torch.int32)
            packed = torch.full((2, 3072, 512), float("nan"), dtype=torch.bfloat16)
            counts = torch.full((8,), -1, dtype=torch.int32)
            pages = torch.full((8, 33), -1, dtype=torch.int32)
            expected = stores.clone()
            expected[:, locs] = fresh[:, :, :512]
            args = (*stores, *fresh, locs, mapping, req, lens, tree.depth, tree.paths,
                    counts, pages, *packed)
            for program in product(range(200), range(2)):
                tl.program_id = program.__getitem__
                op(*(Pointer(x) for x in args), 2048, 1536, 1536, 16)
            self.assertTrue(torch.equal(stores, expected))
            self.assertTrue((counts == p+tree.depth+1).all())
            self.assertTrue(((pages >= 0) & (pages < 48)).all())
            for row in range(8):
                n = int(counts[row])
                physical = pages[row, :(n+63)//64].long()
                visible = packed.view(2, 48, 64, 512)[:, physical].reshape(2, -1, 512)
                indices = torch.cat((torch.arange(p), p+tree.paths[row, :n-p]))
                ref = expected[:, mapping[req[row], indices].long()]
                self.assertTrue(torch.equal(visible[:, :n], ref))
                self.assertEqual(int(visible[:, n:].count_nonzero()), 0)


if __name__ == "__main__":
    unittest.main()
