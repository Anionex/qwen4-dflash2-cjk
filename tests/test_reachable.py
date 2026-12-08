"""Synthetic CPU checks for the paired selector-only CE experiment."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file
from specforge.export.to_sglang import export_to_sglang
from specforge.modeling import build_draft_model

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_train import mini
import convert
import freeze
import rank_validation
import reachable as r
import train
from train_data import LANGS, cpu_batch, index_records
from validation import validate


class TestMasks(unittest.TestCase):
    def test_first_error_coverage_gap_padding_and_dynamic_reach(self):
        class Fixed:
            def score_candidates(self, **kwargs):
                return scores

        # First row has a ranking error at slot two, the second lacks the
        # target at slot one. The third is correct up to the padded tail.
        scores = torch.tensor([[[2., 0.]] * 4] * 3, requires_grad=True)
        target = torch.tensor([[0, 1, 0, 1], [-1, 0, 1, 1], [0, 0, 0, 1]])
        valid = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 0, 0]]).bool()
        batch = dict(ids=None, unary=None, hidden=None, pred=None, valid=valid, target=target,
                     credit=torch.arange(1, 13).view(3, 4).float())
        scale = torch.tensor([.25, .25, .5])
        control, masks, _ = r.selector_loss(Fixed(), batch, scale, "covered")
        expected = F.cross_entropy(scores.flatten(0, 1), target.flatten(), reduction="none",
                                   ignore_index=-1).view(3, 4)
        torch.testing.assert_close(control, (expected * batch["credit"] * valid * scale[:, None]).sum())
        self.assertEqual(int(masks["active"].sum()), 9)
        loss, stats, mass = r.selector_loss(Fixed(), batch, scale, "reachable")
        self.assertEqual(stats["reached"].int().tolist(), [[1, 1, 0, 0], [1, 0, 0, 0], [1, 1, 0, 0]])
        active = [[1, 1, 0, 0], [0, 0, 0, 0], [1, 1, 0, 0]]
        self.assertEqual(stats["active"].int().tolist(), active)
        self.assertEqual(int(stats["ranking_misses"].sum()), 1)
        self.assertEqual(int(stats["coverage_misses"].sum()), 1)
        self.assertEqual(float(mass), 10.25)
        loss.backward()
        self.assertEqual(scores.grad.abs().sum(-1).ne(0).int().tolist(), active)
        with torch.no_grad():
            scores[0, 1] = torch.tensor([0., 2.])
        _, moved, _ = r.selector_loss(Fixed(), batch, scale, "reachable")
        self.assertEqual(moved["active"][0].int().tolist(), [1, 1, 1, 1])


class TestRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(391)
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = root = Path(tmp.name)
        cls.cfg = cfg = mini()
        for mod in (train, convert):
            override = patch.object(mod, "draft_config", return_value=cfg)
            override.start()
            cls.addClassCleanup(override.stop)
        model = build_draft_model(cfg, dtype=torch.bfloat16)
        with torch.no_grad():
            model.candidate_selector.successor_codebook.normal_(std=0.1)
        model.save_pretrained(root/"canonical")
        export_to_sglang(root/"canonical", root/"base")
        weight = convert.sha(root/"base/model.safetensors")
        for override in (patch.object(train, "EXPECTED", weight),
                         patch.dict(r.LOCK["incoai"]["files"], {"model.safetensors": {"sha256": weight}})):
            override.start()
            cls.addClassCleanup(override.stop)
        save_file({k: torch.randn(96, 32, dtype=torch.bfloat16) * .1
                   for k in ("lm_head", "embed_tokens")}, root/"bindings")
        for split in ("train", "val"):
            with (root/split).open("w") as f:
                for i, lang in enumerate(LANGS):
                    name, n = f"{split}-{lang}", 20 + i
                    save_file(dict(input_ids=torch.randint(0, 95, (n,)),
                                   hidden_states=torch.randn(n, 160, dtype=torch.bfloat16),
                                   loss_mask=(torch.arange(n) >= 4).long()), root/name)
                    print(json.dumps(dict(id=name, lang=lang, scenario="unit", path=name)), file=f)

    def args(self, out, *flags):
        root = self.root
        return r.args_for(["--base", str(root/"base"), "--init", str(root/"base"),
                           "--bindings", str(root/"bindings"), "--train", str(root/"train"),
                           "--val", str(root/"val"), "--arm", "B", "--device", "cpu",
                           "--out", str(root/out), "--anchor-budget", "99", "--anchor-prefix", "8",
                           "--anchors", "4", "--lr", ".001", "--save-every", "2", "--chunk", "8",
                           *flags])

    def invoke(self, out, *flags):
        with redirect_stdout(io.StringIO()):
            r.run(self.args(out, *flags))
        return self.root/out

    def test_covered_gradient_matches_official_dpace(self):
        a = self.args("gradient")
        model = train.materialize(a.init, a.bindings, a.backend, a.device).eval().requires_grad_(False)
        selector = model.candidate_selector.requires_grad_(True)
        row = index_records(a.train, self.cfg)[0]
        batch = cpu_batch([row])
        anchors = torch.tensor([4, 5, 6, row.length - 2])
        cache = r.features(model, batch, anchors)
        self.assertEqual(cache["valid"][-1].int().tolist(), [1, 0, 0, 0, 0, 0, 0])
        self.assertTrue(torch.equal(cache["pred"][:, 0], batch["input_ids"][0, anchors]))
        loss, stats, _ = r.selector_loss(selector, cache, torch.full((4,), .25), "covered")
        self.assertGreater(int(stats["active"].sum()), 0)
        path = selector.greedy_path(candidate_ids=cache["ids"], unary_logits=cache["unary"],
                                    hidden_states=cache["hidden"], anchor_token_ids=cache["pred"][:, 0])
        positions = anchors[:, None] + torch.arange(1, 8)
        labels = batch["input_ids"][0, positions.clamp_max(row.length - 1)]
        accepted = (cache["valid"] & (path == labels)).long().cumprod(-1).bool()
        self.assertTrue(torch.equal(accepted, stats["accepted"]))
        loss.backward()
        grads = {k: p.grad.clone() for k, p in selector.named_parameters()}
        self.assertTrue(any(g.count_nonzero() for g in grads.values()))
        model.zero_grad(set_to_none=True)
        a.selector, a.checkpoint_loss, a.weighting = 1., False, "dpace"
        runtime = train.runtime_for(model, a)
        batch.update(anchors=anchors[None], anchor_keep=torch.ones((1, 4), dtype=torch.bool))
        result = runtime(batch, step=0, total_steps=7, collect_detailed_metrics=False)
        (result.numerator / result.denominator).backward()
        for name, p in selector.named_parameters():
            torch.testing.assert_close(p.grad, grads[name], rtol=.01, atol=1e-6, msg=name)

    def test_recovery_cache_validation_and_freeze(self):
        full = self.invoke("full")
        split = self.invoke("split", "--stop-after", "3")
        self.assertFalse(r.read(split/"reachable/audit.json")["complete"])
        with self.assertRaisesRegex(ValueError, "changed inputs"):
            self.invoke("split", "--resume", "--lr", ".0003")
        self.invoke("split", "--resume")
        cache = r.read(full/"cache.json")
        self.assertLess(cache["unique_anchors"], 99)
        self.assertEqual(cache["backbone_calls"], 5)
        audits = []
        rows = []
        for mask in r.MASKS:
            run = r.read(full/mask/"run.json")
            audit = r.read(full/mask/"audit.json")
            audits.append(audit)
            self.assertTrue(audit["complete"])
            self.assertEqual(audit["totals"]["anchors"], 99)
            for name in ("active", "ranking_misses", "covered", "reached", "accepted"):
                self.assertEqual(audit["totals"][name], sum(audit["groups"][k][name] for k in LANGS))
                self.assertEqual(audit["groups"]["zh"][name],
                                 r.read(split/mask/"audit.json")["groups"]["zh"][name])
            self.assertEqual(run["cache_sha256"], cache["sha256"])
            self.assertEqual(audit["schedule_sha256"], r.read(full/"run.json")["schedule_sha256"])
            target = full/mask/"step-000007"
            serving = target/"serving"
            self.assertEqual(convert.sha(serving/"model.safetensors"),
                             convert.sha(split/mask/"step-000007/serving/model.safetensors"))
            self.assertTrue(all(k.startswith("candidate_selector.") for k in audit["export"]["changed"]))
            model = train.materialize(serving, self.root/"bindings", "sdpa", "cpu")
            replay = validate(model, index_records(self.root/"val", self.cfg), "cpu", 8)
            self.assertEqual(replay, r.read(target/"validation.json"))
            fixed = {row["id"]: dict(lang=row["lang"], scenario="unit", suite="original")
                     for row in replay["rows"]}
            rows.append(rank_validation.ordered(replay["rows"], fixed))
            info = freeze.evidence(serving, target/"validation.json", convert.sha(serving/"model.safetensors"),
                                   convert.sha(serving/"config.json"), freeze.initialization("incoai"), 7)
            self.assertEqual(info["kind"], "offline")
        self.assertEqual(audits[0]["totals"]["covered"], audits[1]["totals"]["covered"])
        self.assertGreater(rank_validation.compare(rows[1], rows[0], 100)["score"], 0)
        for left, right in zip(*rows, strict=True):
            for field in ("unary_hits", "nll", "covered"):
                self.assertEqual(left[field], right[field])
        self.assertGreater(audits[0]["totals"]["active"], audits[1]["totals"]["active"])
        self.assertNotEqual(audits[0]["export"]["sha256"], audits[1]["export"]["sha256"])
        with self.assertRaises(FileExistsError):
            self.invoke("full")
        # Input IDs are unchanged. Tapping a different hidden vector still invalidates recovery.
        path = self.root/"train-zh"
        original = path.read_bytes()
        try:
            changed = {k: v.clone() for k, v in load_file(path).items()}
            changed["hidden_states"][0].neg_()
            save_file(changed, path)
            with self.assertRaisesRegex(ValueError, "changed frozen cache"):
                self.invoke("split", "--resume")
        finally:
            path.write_bytes(original)

    def test_c_source_lineage_and_changed_backbone(self):
        base = self.root/"base"
        source = self.root/"fixture-C/step-000008/serving"
        source.mkdir(parents=True)
        state = {k: v.clone() for k, v in load_file(base/"model.safetensors").items()}
        state["fc.weight"].neg_()
        save_file(state, source/"model.safetensors")
        (source/"config.json").write_bytes((base/"config.json").read_bytes())
        hashes = dict(base=train.EXPECTED, init=train.EXPECTED, bindings=convert.sha(self.root/"bindings"),
                      config=convert.sha(convert.ROOT/"configs/draft.yaml"))
        train.dump(source.parent.parent/"run.json", dict(options=dict(steps=8, arm="C"), sha256=hashes))
        audit = dict(bitwise_equal=True, config_differences={}, export_sha256=convert.sha(source/"model.safetensors"))
        train.dump(source.parent/"roundtrip.json", audit)
        out = self.invoke("from-C", "--init", str(source), "--masks", "covered")
        run = r.read(out/"covered/run.json")
        self.assertEqual(run["source"], dict(kind="C", step=8))
        self.assertEqual(run["sha256"]["init"], train.EXPECTED)
        self.assertEqual(run["sha256"]["source"], audit["export_sha256"])
        with self.assertRaisesRegex(ValueError, "only to selector"):
            r.changed_keys(base, source)
        train.dump(source.parent/"roundtrip.json", dict(audit, export_sha256="tampered"))
        with self.assertRaisesRegex(ValueError, "unverified C"):
            self.invoke("bad-C", "--init", str(source))


if __name__ == "__main__":
    unittest.main()
