"""Miniature SpecForge checks for shared selector sweeps and serving exports."""
from dataclasses import replace
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

from safetensors.torch import load_file, save_file
import torch
from specforge.export.to_sglang import export_to_sglang
from specforge.modeling import build_draft_model

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"tests")]
import convert
import selector_scale as ss
from test_train import mini
from train_data import LANGS
import validation_prefix as vp


def read(path):
    return json.loads(path.read_bytes())


class SelectorScaleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = d = Path(tmp.name)
        config = mini()
        cfg = replace(config, spec_config=replace(config.spec_config, selector_top_k=16))
        for module in (convert, ss):
            cls.enterClassContext(patch.object(module, "draft_config", return_value=cfg))
        cls.enterClassContext(patch("fetch.valid", return_value=True))
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(613)
            model = build_draft_model(cfg, dtype=torch.bfloat16)
            for p in model.candidate_selector.parameters():
                p.normal_(std=.55)
            model.save_pretrained(d/"canonical")
            export_to_sglang(d/"canonical", d/"source")
            save_file({k: torch.randn(96, 32, dtype=torch.bfloat16)*.2
                       for k in ("lm_head", "embed_tokens")}, d/"bindings")
            cls.calls = 0
            with (d/"val.jsonl").open("w") as out:
                for i in range(98):
                    name = "v"+str(i)
                    n = 6 + i % 11
                    cls.calls += math.ceil((n-5)/6)
                    save_file(dict(input_ids=torch.randint(0, 95, (n,)),
                                   hidden_states=torch.randn(n, 160, dtype=torch.bfloat16),
                                   loss_mask=(torch.arange(n) >= 4).long()), d/name)
                    print(json.dumps(dict(id=name, path=name, lang=LANGS[i % 5], scenario="mini")), file=out)
        cls.common = ["--val", str(d/"val.jsonl"), "--bindings", str(d/"bindings"),
                      "--chunk", "6", "--device", "cpu", "--draws", "100"]
        vp.main(cls.common + ["--out", str(d/"prefix"), "--base", str(d/"source"),
                              "--draft", "base="+str(d/"source")])
        cls.reference = d/"prefix/base.trace.json"
        cls.args = ["sweep", "--source", str(d/"source"), "--reference", str(cls.reference), *cls.common]
        cls.manifest = ss.main([*cls.args, "--out", str(d/"sweep")])

    def export(self, name, scale, evidence="sweep"):
        return ss.main(["export", "--source", str(self.root/"source"),
                        "--sweep", str(self.root/evidence), "--scale", str(scale),
                        "--out", str(self.root/name)])

    def test_shared_forward_and_reference(self):
        root = self.root/"sweep"
        self.assertEqual(self.manifest["backbone_calls"], self.calls)
        self.assertEqual(read(root/"1.trace.json"), read(self.reference))
        baseline = read(self.reference)["rows"]
        for scale in ss.SCALES:
            alt = read(root/f"{scale:g}.trace.json")["rows"]
            for a, b in zip(alt, baseline, strict=True):
                for offset in (1, 2):
                    self.assertEqual(bytes.fromhex(a["masks"])[offset::3], bytes.fromhex(b["masks"])[offset::3])
        report = read(root/"report.json")
        for cap in ("128", "192"):
            scores = report["caps"][cap]
            self.assertEqual(scores["1"]["weighted_ratio"], 1.)
            for entry in scores.values():
                for lang in LANGS:
                    item = entry["groups"][lang]
                    self.assertEqual(sum(item["first_failure"]),
                                     sum(item["coverage_miss"])+sum(item["ranking_miss"]))

    def test_lower_grid_keeps_the_reference_and_only_exports_measured_scales(self):
        dest = self.root/"lower"
        manifest = ss.main([*self.args, "--lower", "--out", str(dest)])
        self.assertEqual(tuple(manifest["scales"]), ss.LOWER)
        self.assertEqual(read(dest/"1.trace.json"), read(self.reference))
        self.assertEqual(read(dest/"0.75.trace.json"), read(self.root/"sweep/0.75.trace.json"))
        saved = self.export("lower-export", .625, "lower")
        self.assertEqual(saved["scale"], .625)
        with self.assertRaisesRegex(ValueError, "missing from"):
            self.export("lower-missing", 1.125, "lower")

    @torch.no_grad()
    def test_shared_storage_and_changed_decisions(self):
        m = convert.from_serving(self.root/"source")
        sel = m.candidate_selector
        sel.predecessor_codebook.fill_(1)
        sel.successor_codebook.zero_()
        sel.successor_codebook[1, 0] = 1
        sel.hidden_projection.weight.zero_()
        sel.hidden_projection.weight[0, 0] = 1
        shared = ss.SharedDraft(m)
        logits = torch.full((1, 7, 16), -20., dtype=torch.bfloat16)
        logits[..., 0], logits[..., 1] = 1, 0
        shared.greedy_path(candidate_ids=torch.arange(16).repeat(1, 7, 1),
                           unary_logits=logits, hidden_states=torch.ones(1, 7, 32, dtype=torch.bfloat16),
                           anchor_token_ids=torch.tensor([3]))
        self.assertEqual(shared.paths[0][0, :, 0].tolist(), [0, 0, 0, 1, 1])
        for s in shared.selectors.values():
            self.assertIs(s.predecessor_codebook, sel.predecessor_codebook)
            self.assertIs(s.successor_codebook, sel.successor_codebook)
        self.assertEqual(float(sel.hidden_projection.weight[0, 0]), 1.)

    def test_export_reload_and_independent_replay(self):
        d = self.root
        original = load_file(d/"source"/ss.MODEL)
        for scale in (1, 1.125, .75):
            name = f"export-{scale}"
            result = self.export(name, scale)
            served = d/name/"serving"
            self.assertEqual(result["source"], ss.identity(d/"source"))
            self.assertEqual(ss.sha(served/ss.MODEL), result["candidate_sha256"])
            self.assertEqual(ss.sha(served/ss.CONFIG), result["source"]["config_sha256"])
            self.assertTrue(read(d/name/"roundtrip.json")["bitwise_equal"])
            self.assertNotIn(str(self.root), json.dumps(result))
            if scale == 1:
                self.assertEqual(result["candidate_sha256"], result["source"]["weights_sha256"])
                self.assertEqual(result["changed_elements"], 0)
            else:
                self.assertGreater(result["changed_elements"], 0)
            state = load_file(served/ss.MODEL)
            self.assertEqual(set(state), set(original))
            for k, t in original.items():
                wanted = (t.float()*scale).bfloat16() if k == ss.KEY else t
                self.assertTrue(torch.equal(wanted.view(torch.int16), state[k].view(torch.int16)), k)
            with self.assertRaises(FileExistsError):
                self.export(name, scale)
        vp.main(self.common + ["--out", str(d/"reloaded"), "--base", str(d/"source"),
                               "--draft", "real="+str(d/"export-1.125/serving")])
        self.assertEqual(read(d/"reloaded/real.trace.json")["rows"], read(d/"sweep/1.125.trace.json")["rows"])

    def test_evidence_guard(self):
        d = self.root
        forged = read(self.reference)
        forged["rows"][0]["masks"] = "ffffffff"
        forged["rows_sha256"] = vp.digest(forged["rows"])
        (d/"wrong.json").write_text(json.dumps(forged))
        with self.assertRaisesRegex(ValueError, "scale 1 trace differs"):
            ss.main(self.args + ["--reference", str(d/"wrong.json"), "--out", str(d/"wrong")])
        self.assertFalse((d/"wrong").exists())
        shutil.copytree(d/"sweep", d/"tampered")
        (d/"tampered/report.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "changed sweep evidence"):
            self.export("invalid-export", 1.25, "tampered")
        self.assertFalse((d/"invalid-export").exists())
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            ss.scaled(torch.tensor([float("inf")], dtype=torch.bfloat16), .75)


if __name__ == "__main__":
    unittest.main()
