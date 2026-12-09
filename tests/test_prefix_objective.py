"""CPU checks for the prefix objective and the pinned DFlash2 execution path."""
import contextlib
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import test_train as fixtures
import train
from prefix_objective import prefix_terms
from train_data import HEAD_KEY, cpu_batch, index_records


class TestPrefixTerms(unittest.TestCase):
    def test_closed_form_loss_and_cross_position_gradients(self):
        slots = torch.tensor([False, True, True, True])
        ids = torch.tensor([0, 1]).expand(1, 4, 2)
        labels = torch.zeros(1, 4, dtype=torch.long)
        scores = torch.zeros_like(ids, dtype=torch.float32, requires_grad=True)
        values, counts = prefix_terms(scores, ids, labels, slots[None], slots)
        # Conditional probabilities .5, prefix probabilities .5, .25, .125.
        torch.testing.assert_close(values, torch.tensor([[0., 1., 1.5, .875]]))
        values.sum().backward()
        expected = torch.tensor([[0., -1.625, -.625, -.125]])
        torch.testing.assert_close(scores.grad[..., 0], expected)
        torch.testing.assert_close(scores.grad[..., 1], -expected)
        self.assertEqual(tuple(map(int, counts["prefix_hit_2"])), (1, 1))

    def test_stop_at_missing_target_tail_and_padding(self):
        slots = torch.tensor([False, True, False, True, True])
        mask = torch.tensor([[0, 1, 0, 1, 1], [0, 1, 0, 0, 1], [0, 0, 0, 0, 0]])
        ids = torch.tensor([0, 1]).expand(3, 5, 2)
        labels = torch.zeros_like(mask)
        labels[0, 3] = 2  # target absent from top-k, not a class-zero target
        scores = torch.zeros_like(ids, dtype=torch.bfloat16, requires_grad=True)
        values, counts = prefix_terms(scores, ids, labels, mask, slots)
        self.assertEqual(values.dtype, torch.float32)
        torch.testing.assert_close(values, torch.tensor([
            [0., 1., 0., 2., 1.], [0., 1., 0., 0., 1.], [0., 0., 0., 0., 0.]]))
        values.sum().backward()
        self.assertEqual(tuple(map(int, counts["prefix_hit_1"])), (2, 2))
        self.assertEqual(tuple(map(int, counts["prefix_hit_2"])), (0, 1))
        self.assertTrue(torch.equal(scores.grad[:2, 1, 0], torch.full((2,), -1.)))
        self.assertEqual(int(scores.grad.count_nonzero()), 4)

    def test_first_miss_greedy_counts_and_extreme_scores(self):
        slots = torch.tensor([False, True, True])
        ids = torch.tensor([7, 9]).expand(3, 3, 2)
        labels = torch.tensor([[7, 7, 7], [7, 9, 7], [7, 7, 9]])
        scores = torch.tensor([1e4, -1e4]).expand_as(ids).clone().requires_grad_()
        values, counts = prefix_terms(scores, ids, labels, slots.expand_as(labels), slots)
        values.sum().backward()
        self.assertTrue(torch.isfinite(values).all() and torch.isfinite(scores.grad).all())
        self.assertEqual(tuple(map(int, counts["prefix_hit_1"])), (2, 3))
        self.assertEqual(tuple(map(int, counts["prefix_hit_2"])), (1, 3))
        with self.assertRaisesRegex(ValueError, "aligned"):
            prefix_terms(scores, ids, labels, slots[None], slots)

    def test_cli_defaults_and_guards(self):
        args = ["--base", "base", "--bindings", "bindings", "--out", "out",
                "--train", "train", "--val", "val"]
        base = vars(train.args_for(args))
        self.assertNotIn("prefix_objective", base)
        self.assertEqual(base, vars(train.args_for(args + ["--prefix-objective", "0"])))
        with patch("sys.stderr"):
            for extra in (["-1"], ["nan"], ["inf"], ["1", "--selector", "0"]):
                with self.assertRaises(SystemExit):
                    train.args_for(args + ["--prefix-objective", *extra])
            with self.assertRaises(SystemExit):
                train.args_for(args[:6] + ["--val", "val", "--evaluate", "--prefix-objective", "1"])


class TestPrefixTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Reuse the same tiny BF16 serving fixture, with isolated class cleanup.
        class Case(fixtures.TestTrain):
            pass
        Case.setUpClass()
        cls.addClassCleanup(Case.doClassCleanups)
        cls.fixture = Case()

    def test_ce_and_dual_kl_preserve_baseline_terms_and_full_blocks(self):
        case = self.fixture
        p = case.tmp
        records = index_records(p / "train.jsonl", case.config)
        batch = cpu_batch(records)
        batch["anchors"] = torch.tensor([[r.length-r.supervised+i for i in range(4)] for r in records])
        batch["anchor_keep"] = torch.ones_like(batch["anchors"], dtype=torch.bool)
        batch["anchor_keep"][-1, -1] = False
        batch[HEAD_KEY] = torch.randn(*batch["input_ids"].shape, 32, dtype=torch.bfloat16)
        model = train.materialize(p / "base", p / "bindings.safetensors", "sdpa", "cpu")
        flags = ["--base", "base", "--bindings", "bindings", "--out", "out", "--device", "cpu",
                 "--train", "train", "--val", "val", "--chunk", "8", "--anchors", "4", "--checkpoint-loss"]

        def run(opts):
            runtime = train.runtime_for(model, train.args_for(flags + opts))
            model.zero_grad(set_to_none=True)
            with patch.object(model, "project", wraps=model.project) as proj:
                result = runtime(batch, step=0, total_steps=10, collect_detailed_metrics=False)
                result.numerator.backward()
                calls = proj.call_count
            grad = model.candidate_selector.hidden_projection.weight.grad.clone()
            self.assertTrue(torch.isfinite(grad).all())
            self.assertIsNone(model.lm_head.weight.grad)
            self.assertIsNone(model.embed_tokens.weight.grad)
            return result, calls, grad

        for opts in ([], ["--objective", "kl", "--selector-objective", "kl", "--teacher-temperature", ".5"]):
            with self.subTest(opts=opts):
                base, original_calls, old_grad = run(opts)
                extra, calls, grad = run(opts + ["--prefix-objective", ".75"])
                self.assertEqual(calls, original_calls)
                self.assertGreater(calls, 0)
                self.assertTrue(torch.equal(base.denominator, extra.denominator))
                self.assertEqual(tuple(map(int, base.ratios["accepted_draft_tokens"])),
                                 tuple(map(int, extra.ratios["accepted_draft_tokens"])))
                self.assertEqual(int(extra.ratios["prefix_hit_1"][1]), 63)
                loss, denom = extra.ratios["prefix_loss"]
                torch.testing.assert_close(denom, extra.denominator)
                torch.testing.assert_close(extra.numerator, base.numerator + .75 * loss)
                self.assertFalse(torch.equal(old_grad, grad))

    def test_export_resume_and_schedule(self):
        case = self.fixture
        p = case.tmp
        flags = ["--smoke", "--checkpoint-loss"]
        opts = [*flags, "--prefix-objective", "1"]
        with contextlib.redirect_stdout(io.StringIO()):
            case.invoke("prefix-base", *flags, "--stop-after", "5")
            case.invoke("prefix-full", *opts)
            case.invoke("prefix-split", *opts, "--stop-after", "5")
            with self.assertRaisesRegex(ValueError, "changed inputs"):
                case.invoke("prefix-split", *flags, "--resume")
            with self.assertRaisesRegex(ValueError, "changed inputs"):
                case.invoke("prefix-split", *opts, "--prefix-objective", ".25", "--resume")
            case.invoke("prefix-split", *opts, "--resume")
        for name in ("prefix-base", "prefix-split"):
            self.assertEqual((p/name/"schedule.json").read_bytes(), (p/"prefix-full/schedule.json").read_bytes())
        for rel in ("step-000010/serving/model.safetensors", "reloaded.json"):
            self.assertEqual((p/"prefix-full"/rel).read_bytes(), (p/"prefix-split"/rel).read_bytes())
        run = json.loads((p/"prefix-full/run.json").read_text())
        self.assertEqual(run["options"]["prefix_objective"], 1)
        self.assertEqual(run["sha256"]["prefix_objective"], train.sha(train.ROOT/"scripts/prefix_objective.py"))
        logs = [json.loads(line) for line in (p/"prefix-full/progress.jsonl").read_text().splitlines()]
        for row in (r for r in logs if r["event"] == "train"):
            self.assertEqual(row["prefix_hit_1_counts"][1], row["anchors"])
            self.assertGreater(row["prefix_loss"], 0)
            self.assertLessEqual(row["prefix_hit_2_counts"][0], row["prefix_hit_1_counts"][0])


if __name__ == "__main__":
    unittest.main()
