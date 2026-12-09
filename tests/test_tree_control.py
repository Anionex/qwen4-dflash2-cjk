"""Synthetic, CPU-only cases for the same-boundary target diagnostic."""
from pathlib import Path
import sys
from types import SimpleNamespace as Obj
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from branch_tree import Tree
import tree_control as probe


def row():
    return dict(id="synthetic", lang="zh", trial=0, input_ids=[3, 4], output_ids=[10, 11, 12, 13, 14, 15],
                params=dict(max_new_tokens=6), audit=dict(verify=2, truncated_tail=2),
                meta=dict(spec_correct_drafts_histogram=[0, 0, 1, 1]),
                tree=dict(route="tree", rounds=[[3, 3, 6, 3, 3, 4], [4, 0, 3, 5, 5, 2]]))


class ControlTests(unittest.TestCase):
    def test_every_boundary_and_duplicate_history(self):
        t = Tree("cpu", policy="chain7")
        for n in range(1, 9):
            prefix = list(range(101, 101+n))
            plans = {case: probe.layout(case, prefix) for case in probe.CASES}
            self.assertEqual(plans["native"], plans["chain"])
            self.assertEqual(plans["native"], plans["repeat"])
            self.assertEqual(plans["clone"].tokens, plans["move"].tokens)
            self.assertEqual(plans["clone"].depths, plans["move"].depths)
            self.assertEqual(plans["native"].tokens, prefix+[0]*(8-n))
            self.assertEqual(plans["move"].path != plans["clone"].path, 2 <= n <= 4)
            for p in plans.values():
                t.depth.copy_(torch.tensor(p.depths))
                t.lane.copy_(torch.tensor(p.lanes))
                t._layout()
                self.assertEqual(t.paths[p.path[-1], :n].tolist(), p.path)
                for i, j in p.pairs:
                    for end in (i, j):
                        history = [p.tokens[k] for k in t.paths[end, :p.depths[end]+1].tolist()]
                        self.assertEqual(history, prefix[:i+1])

    def test_prediction_readback_including_nonwinning_logits(self):
        logits = torch.zeros((8, 248320))
        logits[0, 23] = 1
        logits[[1, 4], 7] = 4
        logits[4, 8] = 2
        records, twins = probe.predict(None, logits, [0, 4], [21, 7], [(1, 4)])
        self.assertEqual(records, [(23, 1.), (7, 0.)])
        self.assertEqual(twins, [(0, 2.)])
        records, twins = probe.predict(torch.arange(8), None, [0, 4], [7, 6], [(1, 4)])
        self.assertEqual(records, [(0, None), (4, None)])
        self.assertEqual(twins, [(1, None)])

    def test_same_physical_rows_and_forced_state_progression(self):
        fixture = row()
        test = probe.Control([(case, fixture) for case in probe.CASES])
        ctx = Obj(active=True, tree=Tree("cpu", policy="chain7"))

        class Verify:
            def prepare_for_verify(self, batch, worker):
                pos = self.positions[:1]+ctx.tree.depth if ctx.active else self.positions
                return Obj(positions=pos, mrope_positions=pos[None].expand(3, -1)), True

        class Worker:
            def dump_info_records(self):
                return {}

            def _accept_block(self, **kw):
                return "abandoned"

            def forward_batch_generation(self, batch):
                if batch.forward_mode.is_extend():
                    ctx.active = test.active(2, 6)
                    self.blocks, self.commits = [], []
                    self.offset = 0
                    return Obj(next_token_ids=torch.tensor([8]), next_draft_input=Obj(bonus_tokens=torch.tensor([8])))
                spec = Verify()
                pos = 2+self.offset
                spec.positions = torch.arange(pos, pos+8)
                spec.draft_token = torch.tensor([10+self.offset]+[99]*7)
                fb, graph = spec.prepare_for_verify(batch, self)
                self.blocks.append((spec.draft_token.tolist(), fb.positions.tolist()))
                target = spec.draft_token+1
                if test.case == "move" and self.offset:
                    target[0] = 77
                if test.case == "chain" and not self.offset:
                    target[1] = 88
                result = self._accept_block(candidates=spec.draft_token, prefix_lens=torch.tensor([pos]),
                                            target_predict=target, next_token_logits=None)
                n = result.accept_lens.item()
                if ctx.active:
                    self.commits.append(ctx.choice.path[:n].tolist())
                self.offset += n
                return result

        worker = Worker()
        test.install(worker, ctx, Obj(DFlashVerifyInput=Verify, BlockAccept=Obj))
        records, blocks = {}, {}
        for case in probe.CASES:
            batch = Obj(input_ids=torch.tensor([3, 4]), is_extend_in_batch=False,
                        forward_mode=Obj(is_idle=lambda: False, is_extend=lambda: True))
            prefill = worker.forward_batch_generation(batch)
            self.assertEqual(prefill.next_token_ids.item(), 10)
            self.assertEqual(prefill.next_draft_input.bonus_tokens.item(), 10)
            batch.forward_mode.is_extend = lambda: False
            replies = [worker.forward_batch_generation(batch) for _ in range(2)]
            self.assertEqual([v.tokens[0, :v.accept_lens.item()].tolist() for v in replies],
                             [[11, 12, 13], [14, 15]])
            self.assertEqual(worker._accept_block(), "abandoned")
            records[case] = worker.dump_info_records()["control"]
            blocks[case] = worker.blocks
            self.assertEqual(records[case]["steps"], 2)
            if case == "move":
                self.assertEqual(worker.commits, [[0, 4, 5], [0, 4]])
        self.assertEqual(blocks["native"], blocks["chain"])
        self.assertEqual(blocks["clone"], blocks["move"])
        stats = probe.metrics(fixture, records)
        self.assertEqual(stats["pairs"]["native/chain"]["offsets"], [2])
        self.assertEqual(stats["pairs"]["clone/move"]["offsets"], [4])
        self.assertEqual(stats["pairs"]["native/repeat"]["offsets"], [])
        self.assertEqual(stats["pairs"]["clone/move"]["counts"]["after_move_different"], 1)
        total = probe.totals([stats]*2)
        self.assertEqual(total["cases"]["move"]["moves"], 4)
        self.assertEqual(total["pairs"]["native/chain"]["all_different"], 2)
        self.assertEqual(total["positions"], 12)
        self.assertNotIn("scores", str(stats))


if __name__ == "__main__":
    unittest.main()
