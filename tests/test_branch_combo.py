"""CPU checks for the proposal-only build, launcher chain and request evidence."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import bench
import branch_combo as combo
import branch_tree
import servers


def sample(backend, prompt=128, serial=1):
    short = branch_tree.eligible(prompt, 3)
    head = dict(rows=65536, sha256=combo.VOCAB_SHA, backend=backend, warmup=2, captures=1)
    snap = dict(schema=branch_tree.SCHEMA, policy="mass7", rid="req", serial=serial,
                tree=short, prompt=prompt, cap=3, rounds=[[2, 2, 3, 4, 4, 3]] if short else [],
                eager=0, eager_target=0, draft_graphs=1, target_graphs=1, head=head)
    meta = dict(id="req", prompt_tokens=prompt, completion_tokens=3, spec_verify_ct=1,
                spec_num_correct_drafts=1, spec_num_proposed_drafts=7, spec_accept_rate=1/7,
                spec_correct_drafts_histogram=[0, 1], spec_accept_length=3,
                finish_reason=dict(type="length", length=3))
    return snap, dict(meta_info=meta, output_ids=[1, 2, 3])


class Fake:
    def __init__(self, **cfg):
        self.cfg = cfg

    def get_server_info(self):
        return dict(internal_states=[dict(dspark_info_record=dict(tree=self.snap))])


class ComboTests(unittest.TestCase):
    def setUp(self):
        self.cfg = servers.server("candidate", "example", 32768, 8, prefill=-1, draft_backend="flashinfer")
        self.env = {combo.FLAG: str(combo.VOCAB), combo.FLAG+"_SHA256": combo.VOCAB_SHA}

    def test_identity_and_rollback(self):
        original = {"models/qwen4_exp.py": "frozen"}
        changed = {**original, combo.HEAD: combo.HEAD_SHA, "variant/base-python": "digest"}
        with (patch.dict(os.environ, {}, clear=True),
              patch.object(combo.variant, "sources", return_value=changed),
              patch.object(bench, "engine_sources", return_value=original)):
            path = list(sys.path)
            with combo.isolated() as verify:
                root = Path(os.environ["SGLANG_SRC"])/"python/sglang"
                self.assertEqual(sys.path[0], str(root.parent))
                self.assertEqual(os.environ[combo.FLAG+"_SHA256"], combo.VOCAB_SHA)
                with patch.object(bench, "sha", return_value=combo.HEAD_SHA):
                    ledger = verify(Obj(__file__=root/"__init__.py"))
                    with self.assertRaisesRegex(ValueError, "outside"):
                        verify(Obj(__file__=root.parent/"__init__.py"))
                self.assertEqual({k: v for k, v in ledger.items() if not k.startswith("tree/")}, original)
                self.assertEqual(ledger["tree/"+combo.HEAD], combo.HEAD_SHA)
                self.assertEqual(ledger["tree/"+combo.VOCAB.name], combo.VOCAB_SHA)
            self.assertFalse(root.parent.parent.exists())
            self.assertEqual(sys.path, path)
            self.assertNotIn(combo.FLAG, os.environ)
            changed["models/qwen4_exp.py"] = "altered"
            with self.assertRaisesRegex(ValueError, "target inventory"), combo.isolated():
                pass
            with patch.dict(os.environ, Q4_DYNAMIC_VERIFY="1"), self.assertRaisesRegex(
                    ValueError, "unrelated"), combo.isolated():
                pass

    def test_head_must_actually_run_during_capture(self):
        topk = Obj(_Q4_VOCAB=str(combo.VOCAB), __file__="fixture",
                   _project_candidate_logits=lambda h, w, **kw: h.new_empty((7, kw["num_org"])))
        ctx = Obj(snapshot=lambda: dict(serial=8))
        hidden = torch.empty(7, 2048, device="meta", dtype=torch.bfloat16)
        head = Obj(weight=hidden.new_empty(65536, 2048))
        with (patch.dict(os.environ, self.env), patch.object(bench, "sha", return_value=combo.HEAD_SHA),
              patch.object(torch.cuda, "is_current_stream_capturing", side_effect=[False, True])):
            combo.observe(ctx, topk, "pages")
            project = topk._project_candidate_logits
            with self.assertRaisesRegex(ValueError, "bypassed"):
                project(hidden, head, num_org=248320, use_quant_head=False)
            project(hidden, head, num_org=65536, use_quant_head=False)
            with self.assertRaisesRegex(ValueError, "warmup"):
                ctx.snapshot()
            project(hidden, head, num_org=65536, use_quant_head=False)
            self.assertEqual(ctx.snapshot()["head"]["captures"], 1)
            self.assertEqual(ctx.snapshot()["head"]["warmup"], 1)

    def test_both_nested_launchers_and_deployment_audit(self):
        for backend in ("dual", "pages"):
            def run(args):
                self.assertEqual(args, ["--policy", "mass7", "--server", "placeholder"])
                cls = combo.engine.engine_class(Fake, "mass7")
                self.assertIs(cls.run_scheduler_process_func.func, combo.scheduler)
                self.assertEqual(cls.run_scheduler_process_func.args, (backend, "mass7"))
                with self.assertRaisesRegex(ValueError, "full-prefill"):
                    cls(**dict(self.cfg, max_running_requests=2))
                engine = cls(**self.cfg)
                params = bench.params("greedy", 3)
                for serial, n in enumerate((128, 3000, 144), 1):
                    engine.snap, reply = sample(backend, n, serial)
                    checked = engine.audit(reply, n, params)
                    row = dict(meta=reply["meta_info"], input_tokens=n, params=params)
                    self.assertEqual(combo.dual.launcher.summarize(engine.snap, row, "mass7"), checked["tree"])
                    self.assertEqual(checked["tree"]["route"], "tree" if n < 2048 else "linear_graph")
                    self.assertEqual(checked["tree"]["shortlist_graphs_launched"], 1)
                    self.assertEqual(checked["tree"].get("alternative_wins", 0), int(n < 2048))
                    self.assertEqual(checked["counts"]["verify"], 1)
                    with self.assertRaisesRegex(ValueError, "stale"):
                        engine.audit(reply, n, params)
                engine.snap, reply = sample(backend, serial=4)
                engine.snap["head"]["captures"] = 0
                with self.assertRaisesRegex(ValueError, "evidence"):
                    engine.audit(reply, 128, params)
            with (self.subTest(backend=backend), patch.dict(os.environ, {}, clear=True),
                  patch.object(combo, "inventory", return_value={}),
                  patch.object(combo.dual.launcher, "main", side_effect=run) as mock):
                combo.main(["--backend", backend, "--server", "placeholder"])
                mock.assert_called_once()


if __name__ == "__main__":
    unittest.main()
