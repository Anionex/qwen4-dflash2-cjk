"""CPU request alternation and graph-capture contracts for branch_dual.py."""
from pathlib import Path
import sys
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import branch_dual as dual
import branch_engine as engine
import branch_fast as fast
import branch_tree as tree


def batch(rid, p, prefill):
    return Obj(reqs=[Obj(rid=rid, sampling_params=Obj(max_new_tokens=128))],
               forward_mode=Obj(is_idle=lambda: False, is_extend=lambda: prefill),
               is_extend_in_batch=False, input_ids=torch.arange(p))


class DualTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(fast.FastTree, "_layout", tree.Tree._layout))
        self.enterContext(patch.object(fast.FastTree, "visible", tree.Tree.visible))
        self.enterContext(patch.object(engine, "Tree", dual.DualTree))
        self.ctx = ctx = dual.DualSession("cpu", "mass7")
        self.ids = torch.arange(112).reshape(1, 7, 16)
        self.edges = torch.zeros(1, 7, 16, 16)
        self.edges[0, 1, 0, 9] = 1.
        self.edges[0, 2, 9, 4] = 5.
        self.short = Obj(name="short")
        self.long = Obj(name="long", update_mamba_state_after_mtp_verify=lambda: None)
        self.normal = Obj(attn_backend=self.short, captured_req_width=8)
        self.routes = []
        self.draft_ok = self.target_ok = True

        def backend(init_new_workspace):
            self.assertTrue(init_new_workspace)
            self.assertFalse(ctx.active)
            return self.long

        def draft_forward():
            tokens = ctx.tree.propose(self.ids, self.edges)
            self.tokens = tokens.tolist()
            return Obj(can_run_graph=self.draft_ok)

        def run(item):
            req = item.reqs[0]
            self.routes.append(self.target.attn_backend.name)
            if item.forward_mode.is_extend():
                ctx.begin(req.rid, item.input_ids.numel(), req.sampling_params.max_new_tokens)
                return None
            ctx.start_round(req.rid)
            self.draft.forward()
            result = Obj(can_run_cuda_graph=self.target_ok)
            ctx.record(result)
            return result

        self.target = Obj(attn_backend=self.short, decode_cuda_graph_runner=self.normal,
                          init_new_workspace=False, _get_attention_backend=backend)
        self.draft = Obj(forward=draft_forward, decode_cuda_graph_runner=object())
        self.worker = Obj(target_worker=Obj(model_runner=self.target), draft_model_runner=self.draft,
                          _draft_sampler=object(), forward_batch_generation=run)

        def trace(instance, result):
            if instance.active:
                i = instance.steps
                instance.log[i] = torch.tensor([1, instance.prompt+i, 0, 0, 3, 3, 4, 1, 1, 0])
                instance.steps += 1

        self.enterContext(patch.object(fast.FastSession, "record", trace))

    def graph(self, target, *, attn_backend, speculative_num_draft_tokens):
        self.assertIs(attn_backend, self.long)
        self.assertIs(target.attn_backend, self.long)
        self.assertFalse(self.ctx.active)
        return Obj(attn_backend=attn_backend, captured_req_width=speculative_num_draft_tokens)

    def test_alternating_requests_share_one_draft_and_restore_target(self):
        dual.capture_linear(self.worker, self.ctx, self.graph)
        run = self.worker.forward_batch_generation
        primary = [0, 25, 36, 48, 64, 80, 96]
        self.assertEqual(dual.greedy(self.ids, self.edges).tolist(), primary)
        for i, p in enumerate([32, 3000, 1904, 1905, 10], 1):
            rid = f"r{i}"
            run(batch(rid, p, True))
            for _ in range(2):
                run(batch(rid, p, False))
                self.assertIs(self.target.attn_backend, self.short)
                self.assertIs(self.target.decode_cuda_graph_runner, self.normal)
                self.assertEqual(self.tokens == primary, p > 1904)
            self.assertEqual(self.routes[-3:], ["short" if p <= 1904 else "long"]*3)
            snap = self.ctx.snapshot()
            self.assertEqual((snap["draft_graphs"], snap["target_graphs"], snap["serial"]), (2, 2, i))
            self.assertEqual(len(snap["rounds"]), 2 if p <= 1904 else 0)
        self.ctx.stamps[0].fill_(-5)
        with self.assertRaisesRegex(ValueError, "stale route"):
            self.ctx.snapshot()

    def test_graph_miss_refused_and_backend_reset_even_on_error(self):
        dual.capture_linear(self.worker, self.ctx, self.graph)
        run = self.worker.forward_batch_generation
        run(batch("long", 3000, True))
        self.draft_ok = False
        with self.assertRaisesRegex(ValueError, "shared draft"):
            run(batch("long", 3000, False))
        self.assertFalse(self.ctx.in_decode)
        self.assertIs(self.target.attn_backend, self.short)
        self.draft_ok, self.target_ok = True, False
        with self.assertRaisesRegex(ValueError, "missed a model graph"):
            run(batch("long", 3000, False))
        self.assertIs(self.target.decode_cuda_graph_runner, self.normal)
        with self.assertRaisesRegex(ValueError, "between requests"):
            run(batch("new", 3000, False))

    def test_incomplete_second_capture_cannot_replace_first_graph(self):
        def broken(*a, **kw):
            raise RuntimeError("bad capture")
        with self.assertRaisesRegex(RuntimeError, "bad capture"):
            dual.capture_linear(self.worker, self.ctx, broken)
        self.assertTrue(self.ctx.active)
        self.assertIs(self.target.attn_backend, self.short)
        self.assertIs(self.target.decode_cuda_graph_runner, self.normal)

    def test_dual_report_uses_graph_label_and_excludes_abandoned_launch(self):
        row = dict(input_tokens=3000, params=dict(max_new_tokens=128),
                   meta=dict(id="r1", spec_verify_ct=2, finish_reason=dict(type="length")),
                   output_ids=[0]*128, elapsed_ns=1_000_000_000, audit=dict(verify=2))
        snap = dict(schema=tree.SCHEMA, serial=1, rid="r1", policy="mass7",
                    prompt=3000, cap=128, tree=False, rounds=[], eager=0, eager_target=0,
                    draft_graphs=3, target_graphs=3)
        row["tree"] = dual.counters(snap, row, "mass7")
        self.assertEqual(row["tree"]["route"], "linear_graph")
        self.assertEqual(row["tree"]["discarded_overlap"], 1)
        totals = dual.aggregate([row], "mass7")
        self.assertEqual(set(totals), {"linear_graph"})
        self.assertEqual(totals["linear_graph"]["counts"]["draft_graphs_launched"], 3)
        snap["draft_graphs"] = 1
        with self.assertRaisesRegex(ValueError, "graph counters"):
            dual.counters(snap, row, "mass7")


if __name__ == "__main__":
    unittest.main()
