"""Prefix coverage, intact block labels, historical controls and CPU recovery."""
from collections import Counter
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file
from specforge.algorithms.objectives.inputs import prepare_blocks
from specforge.export.to_sglang import export_to_sglang
from specforge.modeling import build_draft_model

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_train import mini
import convert
import train
from train_data import LANGS, Record
from train_prefix import PrefixSampler, audit_run, coverage
from train_schedule import schedule


class TestPrefix(unittest.TestCase):
    def test_cross_cycle_and_independence(self):
        for limit, n in ((1, 4), (12, 2), (7, 13), (128, 384), (192, 68)):
            sampler = PrefixSampler(42, limit)
            reference = PrefixSampler(42, limit)
            counts = Counter({i: 0 for i in range(120, 120+min(limit, n-1))})
            for k in [48, 31, 1, 47, 8, 23, 48] * 4:
                sampler.draw("other", 11, 215, 8)
                positions = sampler.draw("row", 120, n, k)
                self.assertEqual(positions, reference.draw("row", 120, n, k))
                self.assertEqual(positions, sorted(set(positions)))
                self.assertEqual(len(positions), min(limit, n-1, k))
                self.assertTrue(set(positions) <= counts.keys())
                counts.update(positions)
                self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)
        self.assertNotEqual(PrefixSampler(1, 128).draw("row", 0, 200, 48),
                            PrefixSampler(2, 128).draw("row", 0, 200, 48))

    def test_untruncated_successors(self):
        config = mini()
        ids = torch.arange(20)[None]
        anchors = PrefixSampler(42, 3).draw("row", 4, 16, 8)
        self.assertEqual(anchors, [4, 5, 6])
        pos = torch.tensor([anchors])
        blocks = prepare_blocks(config, dict(input_ids=ids, loss_mask=ids >= 4, anchors=pos,
                                             anchor_keep=torch.ones_like(pos, dtype=torch.bool)))
        self.assertEqual(blocks.labels[0, -1].tolist(), list(range(6, 14)))
        self.assertEqual(int(blocks.weights.sum()), 21)
        visit = dict(id="row", visit=0, ids_sha256="fixed", lang="zh", bucket="le4096",
                     input_tokens=20, prompt_tokens=4, supervised_tokens=16,
                     anchors=anchors, prediction_slots=21)
        options = dict(anchors=8, arm=None, seed=42, anchor_prefix=3)
        report = coverage([[visit]], 3, options)["groups"]["zh"]
        self.assertEqual(report["successor_slots_past_prefix"], 18)
        self.assertEqual(report["unique_label_positions"], 9)
        with self.assertRaisesRegex(ValueError, "prediction slot"):
            coverage([[dict(visit, prediction_slots=19)]], 3, options)

    def test_matching_control(self):
        records = [Record(f"{lang}-{n}", lang, "unit", Path("."), size, n, "x")
                   for lang in LANGS for n, size in [(15, 60), (135, 8000), (384, 32768)]]
        args = ["--arm", "C", "--anchor-budget", "967", "--base", "b", "--bindings", "h",
                "--out", "o", "--init", "i", "--train", "t", "--val", "v"]
        old, new = train.args_for(args), train.args_for(args + ["--anchor-prefix", "128"])
        self.assertNotIn("anchor_prefix", vars(old))
        baseline, focused = [schedule(records, a, mini()) for a in (old, new)]
        self.assertEqual(focused, schedule(list(reversed(records)), new, mini()))
        self.assertEqual(focused, schedule(records, old, mini(), sampler=PrefixSampler(old.seed, 128)))
        with self.assertRaisesRegex(ValueError, "either an anchor prefix"):
            schedule(records, new, mini(), sampler=PrefixSampler(old.seed, 128))
        class Duplicate:
            def draw(self, ident, first, n, count):
                return [first, first]
        with self.assertRaisesRegex(ValueError, "distinct ordered"):
            schedule(records, old, mini(), sampler=Duplicate())
        for a, b in zip(baseline, focused, strict=True):
            fields = lambda rows: [(r["id"], r["visit"], r["input_tokens"], r["supervised_tokens"],
                                    len(r["anchors"])) for r in rows]
            self.assertEqual(fields(a), fields(b))
        for plan, options in ((baseline, old), (focused, new)):
            info = coverage(plan, 128, vars(options))["groups"]["all"]
            self.assertEqual(info["anchors"], 967)
            self.assertEqual(info["prefix_share"] == 1, options is new)

    def test_save_resume_and_tamper(self):
        torch.set_num_threads(1)
        torch.manual_seed(12)
        cfg = mini()
        with tempfile.TemporaryDirectory() as work, patch.object(train, "draft_config", return_value=cfg), \
                patch.object(convert, "draft_config", return_value=cfg):
            root = Path(work)
            draft = build_draft_model(cfg, dtype=torch.bfloat16)
            draft.save_pretrained(root/"canonical")
            export_to_sglang(root/"canonical", root/"base")
            save_file({k: torch.randn(96, 32, dtype=torch.bfloat16) * .1
                       for k in ("lm_head", "embed_tokens")}, root/"bindings")
            for split in ("train", "val"):
                with (root/split).open("w") as f:
                    for lang in LANGS:
                        name = f"{split}-{lang}"
                        save_file(dict(input_ids=torch.randint(0, 95, (22,)),
                                       hidden_states=torch.randn(22, 160, dtype=torch.bfloat16),
                                       loss_mask=(torch.arange(22) >= 4).long()), root/name)
                        print(json.dumps(dict(id=name, lang=lang, scenario="u", path=name)), file=f)

            def invoke(name, *options, prefix=7):
                args = ["--out", str(root/name), "--base", str(root/"base"), "--device", "cpu",
                        "--train", str(root/"train"), "--val", str(root/"val"), "--arm", "A",
                        "--bindings", str(root/"bindings"), "--anchor-budget", "57",
                        "--anchor-prefix", str(prefix), "--batch", "2", "--anchors", "4",
                        "--chunk", "8", "--lr", "0.0001", *options]
                with patch.object(train, "EXPECTED", convert.sha(root/"base/model.safetensors")):
                    train.run(train.args_for(args))

            invoke("full")
            invoke("split", "--stop-after", "3")
            self.assertEqual(audit_run(root/"split")["groups"]["all"]["anchors"], 24)
            with self.assertRaisesRegex(ValueError, "changed inputs"):
                invoke("split", "--resume", prefix=8)
            invoke("split", "--resume")
            for name in ("step-000008/serving/model.safetensors", "prefix-coverage.json",
                         "step-000008/validation.json"):
                self.assertEqual(convert.sha(root/"full"/name), convert.sha(root/"split"/name))
            result = audit_run(root/"split")
            self.assertEqual(result, json.loads((root/"split/prefix-coverage.json").read_text()))
            self.assertEqual(result["groups"]["all"]["anchors"], 57)
            self.assertGreater(result["groups"]["all"]["successor_slots_past_prefix"], 0)
            (root/"split/schedule.json").write_text("[]")
            with self.assertRaisesRegex(ValueError, "hash or step"):
                audit_run(root/"split")


if __name__ == "__main__":
    unittest.main()
