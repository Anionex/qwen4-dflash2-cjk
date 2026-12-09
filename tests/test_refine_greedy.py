"""Exercise greedy relabeling with synthetic features and the pinned SpecForge implementation."""
import contextlib
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"tests")]
import test_train as fixtures
import refine_greedy as rg
import train
from common import LOCK, token_hash
from train_data import HEAD_KEY, index_records, cpu_batch


class GreedyRules(unittest.TestCase):
    def test_inclusive_divergence_and_no_bridge(self):
        x = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8], [1, 1, 1, 1], [7, 7, 7, 7]])
        greedy = torch.tensor([[1, 9, 8, 4], [3, 6, 7, 8], [1, 1, 1, 1], [8, 8, 8, 8]])
        mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0], [1, 0, 1, 1], [0, 0, 0, 0]]).float()
        y, active, counts = rg.relabel(x, mask, greedy, torch.zeros_like(x, dtype=torch.bool))
        self.assertEqual(y.tolist(), [[1, 9, 3, 4], [3, 6, 7, 8], [1, 1, 1, 1], [7, 7, 7, 7]])
        self.assertEqual(active.tolist(), [[1, 1, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]])
        self.assertEqual(counts.sum((0, 1)).tolist(), [9, 3, 4, 2, 0, 0])
        self.assertEqual(x[0].tolist(), [1, 2, 3, 4])

    def test_argmax_tie_order_anchor_skip_and_chunking(self):
        head = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16).requires_grad_(False)
        head.weight.copy_(torch.eye(4))
        h = torch.randn(11, 8, 4, dtype=torch.bfloat16, requires_grad=True)
        with torch.no_grad():
            h[:, 0] = torch.nan  # anchor excluded
            h[0, 1] = torch.tensor([2, 2, 1, 2])
        teacher = NS(values=h, head=head)
        for chunk in (1, 4, 32):
            ids, tied = rg.project(teacher, chunk)
            self.assertTrue(torch.equal(ids, h[:, 1:].argmax(-1)))
            self.assertEqual(int(ids[0, 0]), 0)
            self.assertTrue(tied[0, 0])
            self.assertFalse(ids.requires_grad)
        with self.assertRaisesRegex(ValueError, "frozen"):
            rg.project(None, 1)
        with torch.no_grad():
            h[0, 2] = torch.inf
        with self.assertRaises(FloatingPointError):
            rg.project(teacher, 1)

    def test_full_schedule_from_scale_training_index(self):
        # Both files are training metadata. No model weights or validation features.
        reference = ROOT/"evidence/scale/runs/C/run.json"
        self.assertEqual(train.sha(reference), rg.CONTROL_SHA)
        study = ROOT/".run/backup/cloud/work/scale/indices/C.jsonl"
        if not study.exists():
            self.skipTest("local training index is optional")
        parent = json.loads(reference.read_text())
        self.assertEqual(train.sha(study), parent["sha256"]["train"])
        schedule = train.schedule(train.holdout_records(study), NS(**parent["options"]), train.draft_config())
        self.assertEqual(train.digest(schedule), parent["schedule_sha256"])
        self.assertEqual(train.summarize(schedule[:400])["all"]["anchors"], 76800)


class GreedyTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        class Case(fixtures.TestTrain):
            pass
        Case.setUpClass()
        cls.addClassCleanup(Case.doClassCleanups)
        cls.fixture = Case()
        cls.p = p = cls.fixture.tmp
        cls.binding = train.sha(p/"bindings.safetensors")
        head = load_file(p/"bindings.safetensors")["lm_head"]
        rows = []
        for i, item in enumerate(map(json.loads, (p/"train.jsonl").read_text().splitlines())):
            tensors = load_file(p/item["path"])
            ids, mask = tensors["input_ids"], tensors["loss_mask"]
            cut = len(ids)-int(mask.sum())
            hidden = torch.randn(len(ids)-cut, 32, dtype=torch.bfloat16)
            # Most projected tokens agree; every fourth token diverges.
            ids[cut:] = torch.nn.functional.linear(hidden, head).argmax(-1)
            ids[cut+2::4] = (ids[cut+2::4]+1) % 96
            model_hash = token_hash(ids.tolist())
            meta = dict(teacher=LOCK["teacher"]["revision"], recipe="unit",
                        input_sha256=model_hash, prompt_length=str(cut))
            taps, readout = p/f"{i}.tap", p/f"{i}.head"
            save_file(tensors, taps, metadata=dict(meta, positions="0..length-1",
                      tap_ids=json.dumps(list(cls.fixture.config.spec_config.target_features.target_layer_ids))))
            save_file({HEAD_KEY: hidden}, readout, metadata=dict(meta, positions="P-1..L-2"))
            rows.append(dict(item, path=taps.name, head_path=readout.name, head_sha256=train.sha(readout),
                             recipe="unit", input_sha256=model_hash, bindings_sha256=cls.binding))
        (p/"soft.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))

    def options(self, name, *more):
        p = self.p
        return train.args_for(["--base", str(p/"base"), "--bindings", str(p/"bindings.safetensors"),
                               "--train", str(p/"soft.jsonl"), "--val", str(p/"val.jsonl"),
                               "--device", "cpu", "--smoke", "--chunk", "3", "--anchors", "4",
                               "--max-padded-tokens", "56", "--out", str(p/name), "--lr", ".0001",
                               "--checkpoint-loss", *more])

    def test_real_blocks_and_predecessors(self):
        p, a = self.p, self.options("unit")
        records = index_records(a.train, self.fixture.config, soft=True, bindings_sha256=self.binding)
        batch = cpu_batch(records[:2])
        batch["anchors"] = torch.tensor([[r.length-r.supervised+i for i in range(4)] for r in records[:2]])
        batch["anchor_keep"] = torch.tensor([[True]*4, [True]*3+[False]])
        model = train.materialize(p/"base", a.bindings, "sdpa", "cpu")
        with patch.object(train, "needs_teacher", return_value=True):
            runtime = train.runtime_for(model, a)
        wrapped = rg.GreedyObjective(runtime.objective, a.chunk)
        prepared = wrapped(runtime, batch, step=0, total_steps=10, collect_detailed_metrics=False)
        (pred,) = prepared.predictions
        self.assertIsNone(pred.teacher)
        self.assertEqual(pred.mask.sum(1).tolist(), [2, 1, 4, 3, 2, 1, 4, 0])
        for i in range(7):
            k, j = divmod(i, 4)
            start = batch["anchors"][k, j]
            n = int(pred.mask[i].sum())
            self.assertEqual(pred.labels[i, 0], batch["input_ids"][k, start])
            for t in range(1, n+1):
                self.assertEqual(pred.context_inputs["predecessors"][i, t], batch["input_ids"][k, start+t-1])
                self.assertEqual(pred.labels[i, t], model.lm_head(batch[HEAD_KEY][k, start+t-1]).argmax(-1))
        runtime.objective = wrapped
        result = runtime(batch, step=0, total_steps=10, collect_detailed_metrics=False)
        result.numerator.backward()
        self.assertEqual(int(result.ratios["accepted_draft_tokens"][1]), 7)
        self.assertIsNone(model.lm_head.weight.grad)
        self.assertIsNone(model.embed_tokens.weight.grad)
        for layer in (model.fusion.fc, model.candidate_selector.hidden_projection):
            self.assertTrue(torch.isfinite(layer.weight.grad).all())
            self.assertTrue(layer.weight.grad.count_nonzero())

    def test_resume_export_and_unchanged_trainer(self):
        p = self.p
        original = (train.runtime_for, train.update_once, train.needs_teacher)
        with contextlib.redirect_stdout(io.StringIO()):
            report = rg.run(self.options("full"))
            rg.run(self.options("partial", "--stop-after", "5"))
            other = rg.run(self.options("partial", "--resume"))
            with self.assertRaisesRegex(ValueError, "changed inputs"):
                rg.run(self.options("partial", "--resume", "--lr", ".0002"))
            with self.assertRaisesRegex(ValueError, "missing soft targets"):
                rg.run(self.options("bad", "--train", str(p/"train.jsonl")))
            train.run(self.options("baseline"))
        self.assertEqual(original, (train.runtime_for, train.update_once, train.needs_teacher))
        self.assertEqual(report, other)
        self.assertEqual(report, json.loads((p/"full/greedy-summary.json").read_text()))
        self.assertEqual(report["step"], 10)
        totals = report["groups"]["all"]["totals"]
        self.assertGreater(totals["corrected"], 0)
        self.assertGreater(totals["censored"], 0)
        self.assertEqual(totals["retained"]+totals["censored"], totals["eligible"])
        self.assertEqual((p/"full/schedule.json").read_bytes(), (p/"baseline/schedule.json").read_bytes())
        model = "step-000010/serving/model.safetensors"
        self.assertEqual(train.sha(p/"full"/model), train.sha(p/"partial"/model))
        self.assertNotEqual(train.sha(p/"full"/model), train.sha(p/"baseline"/model))
        self.assertEqual((p/"full/reloaded.json").read_bytes(), (p/"partial/reloaded.json").read_bytes())


if __name__ == "__main__":
    unittest.main()
