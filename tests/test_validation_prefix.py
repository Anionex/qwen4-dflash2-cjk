"""Offline terminal semantics, selector errors and a multi-checkpoint CPU replay."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file
from specforge.export.to_sglang import export_to_sglang
from specforge.modeling import build_draft_model

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1]/"scripts")]
from test_train import mini
import convert
import train
from train_data import index_records
import validation
import validation_prefix as vp


def stream(n, triple=(0, 0, 0), ident="one"):
    return dict(id=ident, lang="zh", scenario="unit", prompt_tokens=22,
                tokens=n, masks=bytes(triple * (n-1)).hex())


class TestValidationPrefix(unittest.TestCase):
    def test_bonus_and_cutoff(self):
        for n in range(2, 40):
            misses = vp.evaluate_trace(stream(n), 99)
            self.assertEqual((misses["verifies"], misses["walk_steps"]), (n-1, n))
            self.assertEqual(misses["first_failure"], [n-1] + [0]*6)
            self.assertEqual(misses["coverage_miss"], misses["first_failure"])
            full = vp.evaluate_trace(stream(48, (127,)*3), n)
            self.assertEqual((full["verifies"], full["walk_steps"]), ((n+6)//8, (n+7)//8))
            self.assertEqual(sum(full["first_failure"]), 0)
            self.assertEqual(full["tokens"], n)
        self.assertEqual(vp.summary([vp.evaluate_trace(stream(2), 2)])["al_proxy"], 2.)
        with self.assertRaisesRegex(ValueError, "mask triple"):
            vp.evaluate_trace(dict(stream(3), masks="00"), 2)

    def test_reached_positions_and_independent_paths(self):
        row = stream(6)
        # Selector takes slot 1, loses a unary hit in slot 2, then first
        # misses at the new anchor 2 and stops after a full final run.
        row["masks"] = bytes([1, 2, 3, 0, 15, 15, 0, 0, 0, 3, 3, 3, 1, 1, 1]).hex()
        item = vp.evaluate_trace(row, 6)
        self.assertEqual(item["verifies"], 3)
        self.assertEqual(item["unary_verifies"], 2)
        self.assertEqual(item["topk_verifies"], 2)
        self.assertEqual(item["first_failure"][:2], [1, 1])
        self.assertEqual(item["ranking_miss"][:2], [0, 1])
        self.assertEqual(item["coverage_miss"][:2], [1, 0])
        self.assertEqual(item["selector_lost_top1"][:2], [0, 1])
        self.assertEqual(item["selector_recovered"][:2], [1, 0])
        self.assertEqual(item["reached"][:2], [3, 2])
        self.assertEqual(vp.evaluate_trace(row, 2)["first_failure"], [0]*7)

    def test_paired_replay(self):
        a = [vp.evaluate_trace(stream(9, ident=str(i)), 9) for i in range(3)]
        b = [vp.evaluate_trace(stream(9, (127,)*3, str(i)), 9) for i in range(3)]
        score = vp.paired(b, a, 100)
        self.assertAlmostEqual(score["weighted_ratio"], 8.)
        self.assertEqual(score["paired_95_interval"][0], score["paired_95_interval"][1])
        with self.assertRaisesRegex(ValueError, "unpaired"):
            vp.paired(a, list(reversed(b)), 100)

    def test_real_specforge_swaps_and_cache(self):
        torch.manual_seed(31)
        torch.set_num_threads(1)
        config = mini()
        with tempfile.TemporaryDirectory() as tmp, patch.object(convert, "draft_config", return_value=config), \
                patch("fetch.valid", return_value=True):
            root = Path(tmp)
            model = build_draft_model(config, dtype=torch.bfloat16)
            model.save_pretrained(root/"canonical")
            export_to_sglang(root/"canonical", root/"a")
            second = root/"b"
            second.mkdir()
            (second/"config.json").write_bytes((root/"a/config.json").read_bytes())
            tensors = load_file(root/"a/model.safetensors")
            tensors["fc.weight"] = -tensors["fc.weight"]
            save_file(tensors, second/"model.safetensors")
            save_file({k: torch.randn(96, 32, dtype=torch.bfloat16)*.2 for k in ("embed_tokens", "lm_head")},
                      root/"tables")
            with (root/"val.jsonl").open("w") as f:
                for lang, n in (("zh", 27), ("en", 12), ("ja", 6)):
                    save_file(dict(input_ids=torch.randint(0, 95, (n,)),
                                   hidden_states=torch.randn(n, 160, dtype=torch.bfloat16),
                                   loss_mask=(torch.arange(n) >= 4).long()), root/lang)
                    print(json.dumps(dict(id=lang, lang=lang, scenario="u", path=lang)), file=f)
            common = ["--out", str(root/"out"), "--caps", "5", "100", "--draws", "100"]
            args = common + ["--val", str(root/"val.jsonl"), "--bindings", str(root/"tables"),
                             "--base", str(root/"a"), "--draft", "a="+str(root/"a"),
                             "--draft", "b="+str(second), "--chunk", "4", "--device", "cpu"]
            with patch.object(train, "materialize", wraps=train.materialize) as create:
                vp.main(args)
                self.assertEqual(create.call_count, 1)
                vp.main(args)
                self.assertEqual(create.call_count, 1)
            report = root/"out/report-5-100.json"
            snapshot = json.loads(report.read_text())
            vp.main(common + ["--report-only"])
            self.assertEqual(snapshot, json.loads(report.read_text()))
            vp.main(common + ["--report-only", "--ids", "zh,ja"])
            [subset] = (root/"out").glob("report-5-100-*.json")
            self.assertEqual(json.loads(subset.read_text())["selected_rows"], 2)
            self.assertEqual(snapshot, json.loads(report.read_text()))
            with self.assertRaisesRegex(ValueError, "unknown validation ID"):
                vp.main(common + ["--report-only", "--ids", "unknown"])
            records = index_records(root/"val.jsonl", config)
            for name in ("a", "b"):
                fresh = train.materialize(root/name, root/"tables", "sdpa", "cpu")
                old = validation.validate(fresh, records, "cpu", 4)
                new = snapshot["caps"]["100"][name]["groups"]["all"]
                self.assertEqual(new["walk_proxy"], old["pooled"]["walk_proxy"])
                data = json.loads((root/"out"/f"{name}.trace.json").read_text())
                self.assertEqual([vp.evaluate_trace(r, 100)["walk_steps"] for r in data["rows"]],
                                 [r["walk_steps"] for r in old["rows"]])
                self.assertLessEqual(new["verifies"], new["walk_steps"])
                if name == "b":
                    with torch.no_grad():
                        fresh.eval()
                        for record, row in zip(records, data["rows"], strict=True):
                            batch = train.cpu_batch([record])
                            self.assertEqual(vp.trace_row(fresh, record, batch, 4), row)
            with self.assertRaisesRegex(ValueError, "stale or damaged"):
                vp.main(args + ["--chunk", "5"])
            data["rows"][0]["masks"] = "00"
            (root/"out/b.trace.json").write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "damaged trace"):
                vp.main(common + ["--report-only"])


if __name__ == "__main__":
    unittest.main()
