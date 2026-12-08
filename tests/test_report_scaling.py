"""Exercise the matched-objective figure against public CE and small synthetic ledgers."""
from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "report"))
import scaling


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fake_point(step, ratio, public):
    groups = {lang: dict(walk_proxy_ratio=ratio) for lang in ("zh", "ja", "ko", "en", "code")}
    groups["zh"]["prompts"] = 29
    groups["all"] = dict(prompts=98)
    groups["suite:public"] = dict(prompts=28, walk_proxy_ratio=public)
    return dict(step=step, score=ratio, groups=groups, paired_95_interval=[ratio-.006, ratio+.007])


def synthetic(root, *, changed_schedule=False, wrong_loss=False):
    """Make three 500-update control records without real prompts or model outputs."""
    base = root / "scale"
    rank = dict(split="validation", reference="incoai", validation_sha256="d"*64, draws=2000, seed=42,
                language_weights=dict(zh=60, ja=10, ko=10, en=10, code=10),
                checkpoints={"incoai": fake_point(0, 1, 1)})
    for j, (key, folder, filename) in enumerate(
            (("scaleC", "runs", "rank-C.json"), ("KL", "kl", "rank-KL.json"), ("dual", "dual", "rank-dual.json"))):
        run = base / folder / "C"
        plan = [[i] for i in range(500)]
        if changed_schedule and j == 2:
            plan[0], plan[1] = plan[1], plan[0]
        schedule_sha = hashlib.sha256(json.dumps(plan, separators=(",", ":")).encode()).hexdigest()
        save(run / "schedule.json", plan)
        opts = dict(steps=500, arm="C", anchor_budget=96000, lr=1e-5)
        if j:
            opts["objective"] = "kl"
        if j == 2 and not wrong_loss:
            opts["selector_objective"] = "kl"
        run_sha = save(run / "run.json", dict(options=opts, validation_sha256="d"*64,
                                              schedule_sha256=schedule_sha, sha256={"init": "a"*64}))
        for step in range(100, 501, 100):
            record = fake_point(step, 1+step/100000-j*.002, 1-step/100000+j*.001)
            raw_sha = save(run / f"step-{step:06d}" / "validation.json", {"synthetic": [j, step]})
            rank["checkpoints"][f"{key}@{step}"] = dict(record, run_sha256=run_sha, sha256=raw_sha)
        save(base / filename, rank)


class ScalingTests(unittest.TestCase):
    def setUp(self):
        (ROOT / ".run").mkdir(exist_ok=True)
        tmp = tempfile.TemporaryDirectory(prefix="scaling-test-", dir=ROOT / ".run")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "figures"

    def command(self, *args):
        out = io.StringIO()
        with redirect_stdout(out):
            scaling.main(["--out", str(self.out), *args], root=self.root)
        return json.loads(out.getvalue())

    def test_published_ce(self):
        d = scaling.data(ROOT / "evidence", "ce")
        self.assertEqual([s["key"] for s in d["series"]], ["scaleC"])
        p = d["series"][0]["points"]
        self.assertEqual([v["step"] for v in p], [100, 200, 300, 400, 500])
        self.assertAlmostEqual(p[3]["change_pct"]["weighted"], .84414154032013)
        self.assertAlmostEqual(p[3]["change_pct"]["zh"], .92044707429322)
        self.assertAlmostEqual(p[3]["change_pct"]["public"], -.51347881899871)
        self.assertAlmostEqual(p[3]["weighted_paired_95_pct"][0], .1933744630286)
        self.assertEqual(d["prompts"], {"weighted": 98, "zh": 29, "public": 28})

    def test_all_series_and_no_silent_preview(self):
        synthetic(self.root)
        d = scaling.data(self.root)
        self.assertEqual([s["key"] for s in d["series"]], ["scaleC", "KL", "dual"])
        self.assertEqual([len(s["points"]) for s in d["series"]], [5, 5, 5])
        self.assertEqual(len(scaling.data(self.root, "kl")["series"]), 2)
        self.assertIn("scale/rank-dual.json", d["sources"])
        self.assertNotIn(str(self.root), json.dumps(d))
        (self.root / "scale/rank-dual.json").unlink()
        with self.assertRaises(FileNotFoundError):
            self.command()
        self.assertFalse(self.out.exists())

    def test_reject_unmatched_runs_and_modified_checkpoint(self):
        synthetic(self.root, changed_schedule=True)
        with self.assertRaisesRegex(ValueError, "unequal schedules"):
            scaling.data(self.root)
        synthetic(self.root, wrong_loss=True)
        with self.assertRaisesRegex(ValueError, "objective mismatch"):
            scaling.data(self.root)
        synthetic(self.root)
        save(self.root / "scale/kl/C/step-000500/validation.json", {"modified": True})
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            scaling.data(self.root)
        save(self.root / "scale/runs/C/schedule.json", [[0]]*500)
        with self.assertRaisesRegex(ValueError, "schedule digest"):
            scaling.data(self.root)

    def test_reject_invalid_rank(self):
        synthetic(self.root)
        path = self.root / "scale/rank-dual.json"
        original = path.read_bytes()
        for operation in (
            lambda r: r.update(reference="original"),
            lambda r: r.update(validation_sha256="e"*64),
            lambda r: r.update(split="invalid"),
            lambda r: r["checkpoints"].pop("KL@500"),
            lambda r: r["checkpoints"]["dual@400"].update(step=300),
            lambda r: r["checkpoints"]["dual@300"].update(paired_95_interval=[1.1, .9]),
            lambda r: r["checkpoints"]["scaleC@200"].update(score=float("nan")),
            lambda r: r["checkpoints"]["KL@200"]["groups"]["zh"].update(walk_proxy_ratio=1.2),
            lambda r: r["checkpoints"]["KL@100"]["groups"]["suite:public"].update(prompts=27),
        ):
            rank = json.loads(original)
            operation(rank)
            save(path, rank)
            with self.subTest(operation=operation), self.assertRaises(ValueError):
                scaling.data(self.root)

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "install report/requirements.txt")
    def test_build_clean_rebuild_and_edited_output_guard(self):
        synthetic(self.root)
        self.out.mkdir()
        neighbor = self.out / "screening.png"
        neighbor.write_bytes(b"unrelated")
        hashes = self.command()
        self.assertEqual(set(hashes), {"scaling.png", "scaling.svg"})
        manifest = self.out / "scaling.values.json"
        first = manifest.read_bytes()
        self.assertEqual(json.loads(first)["files"], hashes)
        for name, checksum in hashes.items():
            self.assertEqual(hashlib.sha256((self.out / name).read_bytes()).hexdigest(), checksum)
        svg = self.out / "scaling.svg"
        ET.parse(svg)
        for label in ("Weighted score", "Chinese", "Public validation", "Paired 95% CI in A",
                      "Token + selector KL", "Step 500"):
            self.assertIn(label, svg.read_text())
        self.assertEqual(set(self.command("--clean")), {*hashes, manifest.name})
        self.assertEqual(list(self.out.iterdir()), [neighbor])
        self.assertEqual(self.command(), hashes)
        self.assertEqual(first, manifest.read_bytes())
        svg.write_text("manually changed")
        with self.assertRaisesRegex(ValueError, "changed output"):
            self.command("--clean")
        self.assertEqual(svg.read_text(), "manually changed")
        self.assertTrue(manifest.is_file())
        self.assertEqual(neighbor.read_bytes(), b"unrelated")


if __name__ == "__main__":
    unittest.main()
