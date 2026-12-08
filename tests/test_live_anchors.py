"""Paired live-anchor coverage and CPU checkpoint tests. All training data is synthetic."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from specforge.algorithms.objectives.inputs import host_anchor_inputs

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_live_select as bank_fixture
import test_train as model_fixture
import live_anchors as la
import live_select
import supervision
import train
import train_schedule
from common import LOCK, ROOT, atomic_json
from train_data import LANGS, Record, index_records
from train_groups import BUCKETS


class TestAnchors(unittest.TestCase):
    def test_unfed_eos_and_truncated_tail(self):
        qa = dict(kept=9, discarded_after_stop=0, steps=[dict(offset=0, commit=8, accepted=7),
                                                        dict(offset=8, commit=1, accepted=0)])
        self.assertEqual(la.offsets(qa), {0: 7})
        clipped = dict(qa, kept=3, discarded_after_stop=5, steps=qa["steps"][:1])
        self.assertEqual(la.offsets(clipped), {0: 2})
        qa["steps"][1]["offset"] -= 1
        with self.assertRaisesRegex(ValueError, "boundary"):
            la.offsets(qa)

    def test_shared_random_scores_and_unshifted_positions(self):
        starts = {"x": {0: 2, 3: 5, 9: 1, 11: 0, 12: 4, 17: 1}}
        samplers = [la.Sampler(starts, name, 42) for name in la.ARMS]
        first, n = 4174, 21
        pos = torch.arange(first+n)[None]
        for epoch, request in enumerate([48, 3, 5, 2, 1]):
            q = min(len(starts["x"]), request)
            uniform, visited = [sampler.draw("x", first, n, request) for sampler in samplers]
            stock = host_anchor_inputs({"input_ids": pos, "loss_mask": pos >= first},
                                       num_anchors=q, seed=42, sample_ids=["x"], epoch=epoch)
            self.assertEqual(uniform, stock["anchors"][0].tolist())
            self.assertEqual(len(visited), q)
            self.assertEqual(sorted(set(visited)), visited)
            ok = {first + i for i in starts["x"]}
            self.assertTrue(set(visited) <= ok)
            self.assertTrue((set(uniform) & ok) <= set(visited))
        with self.assertRaisesRegex(ValueError, "invalid live offset"):
            la.Sampler({"x": {n-1: 0}}, "live", 42).draw("x", first, n, 1)

    def test_full_budget_and_cost_matching(self):
        torch.set_num_threads(1)
        records = [Record(f"{lang}-{size}-{i}", lang, "unit", Path("."), size, 168, "sha")
                   for lang in LANGS for size in (224, 4700, 17000) for i in range(24)]
        starts = {r.id: dict.fromkeys(range(0, 167, 4), 3) for r in records}
        args = SimpleNamespace(seed=42, anchors=48, batch=4, arm="C", steps=200, anchor_budget=38400)
        cfg = model_fixture.mini()
        plans = [la.schedule(records, args, cfg, sampler=la.Sampler(starts, arm, 42)) for arm in la.ARMS]
        self.assertEqual(la.visits(plans[0]), la.visits(plans[1]))
        self.assertNotEqual(la.digest(plans[0]), la.digest(plans[1]))
        reports = [la.profile(p, starts, live_only=i == 1) for i, p in enumerate(plans)]
        for plan in plans:
            self.assertEqual(len(plan), 200)
            self.assertTrue(all(sum(len(row["anchors"]) for row in update) == 192 for update in plan))
        for key, control in reports[0].items():
            for field in ("visits", "anchors", "input_tokens", "supervised_tokens", "unique_samples"):
                self.assertEqual(control[field], reports[1][key][field])
        self.assertLess(reports[0]["all"]["on_path_share"], 1.)
        self.assertEqual(reports[1]["all"]["on_path_share"], 1.)
        self.assertEqual(reports[1]["all"]["anchors"], 38400)
        self.assertEqual(reports[1]["all"]["visits"], 1000)
        self.assertEqual(la.profile(plans[1][:100], starts)["all"]["anchors"], 19200)


class TestVerifiedBank(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Borrow the real 10240-wide synthetic tap fixture, including receipt generation.
        fixture = bank_fixture.TestLiveSelect()
        fixture.setUpClass()
        cls.addClassCleanup(fixture.doClassCleanups)
        p = fixture.root
        selected = fixture.args("indices", "--anchors", "2", "--batch", "1", "--anchor-budget", "16")
        selected.anchor_prefix = None
        live_select.build(selected)
        cls.opts, cls.args = la.args_for(["--bank", str(p/"bank"), "--indices", str(selected.out),
                   "--val", str(selected.val), "--bindings", str(selected.bindings), "--init", str(p),
                   "--out", str(p/"plan-only"), "--anchors", "2", "--batch", "1", "--anchor-budget", "16",
                   "--plan-only", "--device", "cpu"])

    def test_real_receipt_checks_and_forecast(self):
        with redirect_stdout(io.StringIO()):
            study = la.run(self.opts, self.args)
        self.assertEqual(study["source"]["offsets"], 30)
        self.assertEqual(study["source"]["selected_rows"], 15)
        self.assertFalse(self.args.out.exists())
        schedules = study["schedules"]
        self.assertEqual(schedules["original-C"]["sha256"], schedules["matched-uniform"]["sha256"])
        self.assertEqual(schedules["live"]["groups"]["all"]["on_path_share"], 1.)

    def test_cross_bank_and_feature_tamper(self):
        bank = self.opts.bank
        qa = bank/"qa.jsonl"
        first = next(la.read_rows(self.args.train))
        tap = self.args.train.parent/first["path"]
        for path, problem in [(qa, "QA ledger"), (tap, "changed feature")]:
            old = path.read_bytes()
            try:
                path.write_bytes(old[:-1] + bytes([old[-1] ^ 1]))
                with self.assertRaisesRegex(ValueError, problem):
                    la.verified_offsets(bank, self.args)
            finally:
                path.write_bytes(old)
        path = bank/"recipe.json"
        old = path.read_bytes()
        try:
            recipe = json.loads(old)
            recipe["fields"]["split"] = "validation"
            recipe["sha256"] = la.live.signature(recipe["fields"])
            atomic_json(path, recipe)
            with self.assertRaisesRegex(ValueError, "training bank"):
                la.verified_offsets(bank, self.args)
        finally:
            path.write_bytes(old)


class TestCPUTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture = model_fixture.TestTrain()
        fixture.setUpClass()
        cls.addClassCleanup(fixture.doClassCleanups)
        cls.root = p = fixture.tmp.resolve()
        short = lambda n: BUCKETS[(n-24) % 3]
        for override in (patch.object(train_schedule, "bucket", short), patch.object(supervision, "bucket", short),
                         patch.dict(LOCK["incoai"]["files"], {"model.safetensors": {"sha256": train.EXPECTED}})):
            override.start()
            cls.addClassCleanup(override.stop)
        (p/"C.jsonl").write_bytes((p/"train.jsonl").read_bytes())
        records = index_records(p/"C.jsonl", fixture.config)
        val = index_records(p/"val.jsonl", fixture.config)
        live_select.audit.write_jsonl(p/"ledger", [
            dict(id=r.id, lang=r.lang, scenario=r.scenario, tokens=r.length, input_sha256=r.ids_hash,
                 prompt_tokens=r.length-r.supervised, assistant_tokens=r.supervised, path="absent-" + r.id)
            for r in val])
        cls.streams = {r.id: {0: 2, 3: 2, 6: 2, 9: 2} for r in records}
        cls.origin = dict(input_sha256=dict(base=train.EXPECTED, init=train.EXPECTED,
            config=la.bench.sha(ROOT/"configs/draft.yaml"), bindings=la.bench.sha(p/"bindings.safetensors"),
            train=la.bench.sha(p/"C.jsonl"), val=la.bench.sha(p/"ledger")))
        _, a = cls.params("full")
        plan = la.schedule(records, a, fixture.config)
        atomic_json(p/"summary.json", dict(planned=dict(schedule_sha256=la.digest(plan))))

    @classmethod
    def params(cls, name, *extra):
        p = cls.root
        return la.args_for(["--bank", str(p), "--indices", str(p), "--val", str(p/"ledger"),
                  "--init", str(p/"base"), "--base", str(p/"base"), "--bindings", str(p/"bindings.safetensors"),
                  "--out", str(p/name), "--batch", "1", "--anchors", "2", "--anchor-budget", "8",
                  "--save-every", "2", "--device", "cpu", "--lr", ".0002", "--chunk", "4", *extra])

    def invoke(self, name, *extra, origin=None):
        with patch.object(la, "verified_offsets", return_value=(self.streams, origin or self.origin)), \
                redirect_stdout(io.StringIO()):
            return la.run(*self.params(name, *extra))

    def test_training_identity_exposure_and_resume(self):
        self.invoke("full")
        self.invoke("split", "--stop-after", "2")
        with self.assertRaisesRegex(ValueError, "changed paired design"):
            self.invoke("split", "--resume", origin=dict(self.origin, qa_sha256="changed"))
        self.invoke("split", "--resume")
        weights = []
        for arm in la.ARMS:
            root = self.root/"full"/arm
            run = la.bench.load(root/"run.json")
            self.assertEqual(run["options"]["live_anchor_arm"], arm)
            self.assertTrue(run["options"]["defer_validation"])
            for step in (2, 4):
                sub = f"step-{step:06d}"
                report = la.bench.load(root/sub/"anchor-exposure.json")
                self.assertEqual(report["groups"]["all"]["anchors"], step*2)
                sha = la.bench.sha(root/sub/"serving/model.safetensors")
                self.assertEqual(sha, la.bench.sha(self.root/"split"/arm/sub/"serving/model.safetensors"))
                self.assertEqual(sha, report["export_sha256"])
                self.assertEqual(report["schedule_sha256"], run["schedule_sha256"])
            weights.append(sha)
        self.assertNotEqual(*weights)


if __name__ == "__main__":
    unittest.main()
