"""All test inputs, model files and selection records are synthetic and local."""
from collections import Counter
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import bench
import freeze


def write(path, obj):
    path.write_bytes(freeze.canonical(obj))


class FreezeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root/"synthetic-sources"
        self.public = self.root/"synthetic-public"
        self.source.mkdir()
        self.public.mkdir()
        self.frozen, self.test = self.root/"frozen", self.root/"offline"
        self.step = self.root/"experiment"/"step-000019"
        self.candidate = self.step/"serving"
        self.candidate.mkdir(parents=True)
        (self.candidate/freeze.MODEL).write_bytes(b"synthetic checkpoint")
        write(self.candidate/freeze.CONFIG, {"architectures": ["DFlash2DraftModel"], "block_size": 8})
        self.model_hash = freeze.sha(self.candidate/freeze.MODEL)
        self.cfg_hash = freeze.sha(self.candidate/freeze.CONFIG)
        init = freeze.LOCK["incoai"]["files"][freeze.MODEL]["sha256"]
        write(self.step.parent/"run.json", {"sha256": {"init": init}, "options": {"steps": 20}})
        write(self.step/"roundtrip.json", dict(export_sha256=self.model_hash, bitwise_equal=True,
                                              config_differences={}))
        self.selection = self.step/"validation.json"
        write(self.selection, dict(pooled={"tokens": 4}, groups={"zh": {"tokens": 4}},
                                   private_path=str(self.root)))
        self.manifest = self.root/"synthetic-verified.json"
        splits = {}
        counts = {"original": [40, 15, 15, 15, 15], "long": [4]*5, "public": [28, 14, 14, 12, 12]}
        for suite, (split, n) in freeze.SOURCES.items():
            rows = []
            for lang, count in zip(freeze.LANGS, counts[suite]):
                for i in range(count):
                    text = f"fixture {suite} {lang} {i}"
                    row = dict(id=freeze.digest(text.encode())[:20], lang=lang, prompt=text,
                               scenario=["qa", "coding", "dialogue"][i % 3])
                    if suite == "long":
                        row.update(bucket=("medium", "long")[i % 2])
                    if suite == "public":
                        row.update(benchmark=f"fixture-benchmark-{i%3}")
                    rows.append(row)
            self.assertEqual(len(rows), n)
            path = (self.public if suite == "public" else self.source)/(split+".jsonl")
            # The input commitments cover exact source bytes, including whitespace.
            path.write_bytes(freeze.serialize(rows))
            splits[split] = dict(rows=n, sha256=freeze.sha(path), languages=Counter(r["lang"] for r in rows),
                                 scenarios=Counter(r["scenario"] for r in rows))
        write(self.manifest, dict(revision=freeze.LOCK["teacher"]["revision"], splits=splits))
        fixture = patch.object(freeze, "VERIFIED", self.manifest)
        fixture.start()
        self.addCleanup(fixture.stop)
        self.server = self.root/"server.json"
        write(self.server, dict(model_path="fake-teacher", speculative_algorithm="DFLASH",
                                speculative_draft_model_path=str(self.frozen)))

    def cli(self, *args):
        with contextlib.redirect_stdout(io.StringIO()):
            return freeze.main(list(map(str, args)))

    def seal(self, *extra):
        with patch.object(freeze, "read_source", side_effect=AssertionError("early input access")):
            return self.cli("seal", "--candidate", self.candidate, "--out", self.frozen,
                            "--revision", "a"*40, "--init", "incoai", "--step", "19",
                            "--selection", self.selection, "--subset", "brief=original:3,long:2,public:all",
                            "--subset", "tiny=original:1,long:0,public:2", *extra)

    def assemble(self, *extra):
        return self.cli("assemble", "--candidate", self.frozen, "--sealed-dir", self.source,
                        "--public-sealed-dir", self.public, "--out", self.test, *extra)

    def verify(self, *extra):
        return self.cli("verify", "--candidate", self.frozen, "--test-dir", self.test, *extra)

    def test_independent_panel_is_bound_through_assembly(self):
        fixture = json.loads(self.manifest.read_bytes())
        fixture["schema"] = "cjk-independent-acceptance/v1"
        source = self.root/"new-panel.json"
        write(source, fixture)
        with patch.object(freeze, "FOLLOWUP", source), patch.object(freeze, "FOLLOWUP_SHA", freeze.sha(source)):
            self.seal("--panel", "independent")
            self.assemble()
            self.verify()
            lock = freeze.read_seal(self.frozen)
            self.assertEqual(lock["panel"], "independent")
            self.assertEqual(lock["panel_sha256"], freeze.sha(source))
            source.write_bytes(source.read_bytes()+b" ")
            with self.assertRaisesRegex(ValueError, "changed independent"):
                self.verify()

    def bench_args(self, mode, *extra):
        return bench.args_for(["--split", "test", "--freeze", str(self.test/"freeze.json"),
                               "--prompts", str(self.test/"test.jsonl"), "--server", str(self.server),
                               "--mode", mode, "--out", str(self.root/"results"), *extra])

    def test_blend_proof_binds_both_endpoints(self):
        folder = self.root/"mix"
        candidate = folder/"serving"
        candidate.mkdir(parents=True)
        init = freeze.initialization("incoai")
        origin = dict(kind="initialization", alias=init["alias"], revision=init["revision"],
                      model_sha256=init["sha256"])
        write(folder/"roundtrip.json", dict(export_sha256=self.model_hash, bitwise_equal=True,
                                            config_differences={}))
        write(self.selection, dict(split="validation", candidate_sha256=self.model_hash,
                                   config_sha256=self.cfg_hash))
        right = dict(kind="checkpoint", step=10, model_sha256="2"*64, inputs_sha256={"init": init["sha256"]})
        recipe = dict(format="qwen4-dflash2-cjk/blend-v1", teacher_revision=freeze.LOCK["teacher"]["revision"],
                      initialization=origin, candidate_sha256=self.model_hash, config_sha256=self.cfg_hash,
                      finite=True, roundtrip_sha256=freeze.sha(folder/"roundtrip.json"),
                      left=dict(right, step=25, model_sha256="1"*64), right=right, left_weight=.5, right_weight=.5)
        write(folder/"blend.json", recipe)
        def proof(steps):
            return freeze.evidence(candidate, self.selection, self.model_hash, self.cfg_hash, init, steps)
        self.assertEqual([p["step"] for p in proof(35)["endpoints"]], [25, 10])
        self.assertEqual(proof(35)["blend_sha256"], freeze.sha(folder/"blend.json"))
        with self.assertRaisesRegex(ValueError, "blend step"):
            proof(25)
        write(folder/"blend.json", dict(recipe, candidate_sha256="3"*64))
        with self.assertRaisesRegex(ValueError, "blend provenance"):
            proof(35)

    def test_portable_repeatable_assembly_and_bench(self):
        receipt = self.seal()
        self.assertEqual(freeze.sha(self.frozen/freeze.SEAL), receipt["lock_sha256"])
        with self.assertRaises(FileExistsError):
            self.seal()
        # The frozen export is an independent copy and verification needs no training files.
        (self.candidate/freeze.MODEL).write_bytes(b"later training")
        result = self.assemble("--lock-sha256", receipt["lock_sha256"])
        with self.assertRaises(FileExistsError):
            self.assemble()
        self.assertEqual(result["test_rows"], 200)
        self.assertEqual(result["subsets"], dict(all=200, original=100, long=20, public=80, brief=105, tiny=15))
        self.assertTrue(self.verify()["verified"])
        second = self.root/"another-acceptance"
        self.assemble("--out", second)
        for file in self.test.rglob("*"):
            if file.is_file():
                self.assertEqual(file.read_bytes(), (second/file.relative_to(self.test)).read_bytes())
        final = bench.load(self.test/"freeze.json")
        self.assertNotIn(str(self.root), json.dumps(final))
        self.assertNotIn("private_path", json.dumps(final))
        self.assertLess((self.test/"freeze.json").stat().st_size, 8192)
        self.assertEqual(final["validation_selection"]["sha256"], freeze.sha(self.selection))
        self.assertEqual(final["revision"], "a"*40)
        self.assertEqual(final["initialization"]["alias"], "incoai")
        self.assertEqual(final["step"], 19)
        self.assertTrue(final["frozen_at"].endswith("+08:00"))
        rows = list(bench.read_rows(self.test/"test.jsonl"))
        self.assertEqual([r["suite"] for r in rows], ["original"]*100+["long"]*20+["public"]*80)
        brief = (self.test/"ids/brief.txt").read_text().splitlines()
        self.assertEqual([r["id"] for r in rows if r["id"] in set(brief)], brief)
        per_bucket = Counter((r["lang"], r["bucket"]) for r in rows if r["id"] in brief and r["suite"] == "long")
        self.assertEqual(len(per_bucket), 10)
        self.assertEqual(set(per_bucket.values()), {1})
        sampled = set(freeze.stratified(rows, {"long": 1}))
        buckets = Counter(r["bucket"] for r in rows if r["id"] in sampled)
        self.assertEqual(sorted(buckets.values()), [2, 3])
        for mode in ["ar", "mtp", "candidate", *[k for k in bench.LOCK if k != "teacher"]]:
            args = self.bench_args(mode, "--ids", "@"+str(self.test/"ids/brief.txt"))
            self.assertEqual(bench.check_freeze(args), final)
        args = self.bench_args("candidate")
        self.assertEqual(bench.configure(args, bench.check_freeze(args))[2:], (self.model_hash, self.cfg_hash))
        with self.assertRaisesRegex(ValueError, "precommitted"):
            bench.check_freeze(self.bench_args("ar", "--ids", rows[0]["id"]))
        with self.assertRaisesRegex(ValueError, "sampling IDs"):
            bench.check_freeze(self.bench_args("ar", "--ids", "@"+str(self.test/"ids/public.txt"),
                                               "--sample-ids", "@"+str(self.test/"ids/original.txt")))
        ids = self.test/"ids/public.txt"
        ids.chmod(0o600)
        ids.write_text(rows[0]["id"]+"\n")
        with self.assertRaisesRegex(ValueError, "precommitted"):
            bench.check_freeze(self.bench_args("mtp", "--sample-ids", "@"+str(ids)))
        with self.assertRaisesRegex(ValueError, "ID file changed"):
            self.verify()

    def test_reject_before_opening_any_test(self):
        receipt = self.seal()
        with patch.object(freeze, "read_source", side_effect=AssertionError("early input access")):
            with self.assertRaisesRegex(ValueError, "lock bytes"):
                self.assemble("--lock-sha256", "0"*64)
            for name in (freeze.CONFIG, freeze.MODEL):
                path = self.frozen/name
                raw = path.read_bytes()
                path.chmod(0o600)
                path.write_bytes(raw+b" ")
                with self.assertRaisesRegex(ValueError, "frozen weights or config"):
                    self.assemble()
                path.write_bytes(raw)
            self.assertEqual(receipt["lock_sha256"], freeze.sha(self.frozen/freeze.SEAL))
            path = self.frozen/freeze.SEAL
            path.chmod(0o600)
            write(path, dict(bench.load(path), step=6))
            with self.assertRaisesRegex(ValueError, "candidate seal"):
                self.assemble()
        self.assertFalse(self.test.exists())

    def test_source_and_combined_digests(self):
        self.seal()
        source = self.source/"test_long.jsonl"
        raw = source.read_bytes()
        source.write_bytes(raw+b"\n")
        with self.assertRaisesRegex(ValueError, "sealed input hash"):
            self.assemble()
        self.assertFalse(self.test.exists())
        source.write_bytes(raw)
        self.assemble()
        args = self.bench_args("candidate")
        final = bench.check_freeze(args)
        config = self.frozen/freeze.CONFIG
        config.chmod(0o600)
        config.write_bytes(config.read_bytes()+b" ")
        with self.assertRaisesRegex(ValueError, "frozen candidate"):
            bench.configure(args, final)
        prompts = self.test/"test.jsonl"
        written = prompts.read_bytes()
        prompts.chmod(0o600)
        prompts.write_bytes(written+b"\n")
        with self.assertRaisesRegex(ValueError, "sealed test"):
            bench.check_freeze(self.bench_args("ar"))
        changed = list(bench.read_rows(prompts))
        changed[0]["prompt"] = "synthetic replacement"
        prompts.write_bytes(freeze.serialize(changed))
        forged = dict(final, test_sha256=freeze.sha(prompts))
        del forged["freeze_sha256"]
        forged["freeze_sha256"] = freeze.digest(freeze.canonical(forged))
        with self.assertRaisesRegex(ValueError, "does not reproduce original"):
            freeze.verify_manifest(forged, prompts)
        prompts.write_bytes(written)
        receipt = self.test/"freeze.json"
        receipt.chmod(0o600)
        write(receipt, dict(final, config_sha256="a"*64))
        with self.assertRaisesRegex(ValueError, "freeze digest"):
            bench.check_freeze(self.bench_args("ar"))

    def test_selection_and_quota_guardrails(self):
        for plan in ("public=long:1", "repeat=long:5", "invalid=wrong:4",
                     "dup=long:1,long:2", "empty=original:0", "../leak=original:1"):
            with self.subTest(plan=plan), self.assertRaises(ValueError):
                self.seal("--subset", plan)
        with self.assertRaisesRegex(ValueError, "step mismatch"):
            self.seal("--step", "7")
        with self.assertRaisesRegex(ValueError, "initialization"):
            self.seal("--init", "original")
        online = self.root/"synthetic-report.json"
        for split, config in (("test", self.cfg_hash), ("validation", "0"*64)):
            write(online, dict(split=split, metadata={"trial": dict(split=split,
                  draft_sha256=self.model_hash, draft_config_sha256=config)}))
            with self.assertRaisesRegex(ValueError, "validation"):
                self.seal("--selection", online)
        self.assertFalse(self.frozen.exists())
        write(online, dict(split="validation", metadata={"trial": dict(split="validation",
              draft_sha256=self.model_hash, draft_config_sha256=self.cfg_hash)}))
        self.seal("--selection", online)
        proof = bench.load(self.frozen/freeze.SEAL)["validation_selection"]
        self.assertEqual(proof["kind"], "online")
        self.assertEqual(proof["sha256"], freeze.sha(online))

    def test_model_and_data_locks_are_bound(self):
        self.seal()
        with patch.object(freeze, "read_source", side_effect=AssertionError("early input access")):
            with patch.dict(freeze.LOCK, {"changed": {"revision": "x"}}):
                with self.assertRaisesRegex(ValueError, "commitments changed"):
                    self.assemble()
            manifest = bench.load(self.manifest)
            manifest["splits"]["test_public"]["sha256"] = "f"*64
            write(self.manifest, manifest)
            with self.assertRaisesRegex(ValueError, "commitments changed"):
                self.assemble()

    def test_rehashed_incomplete_provenance_is_rejected(self):
        self.seal()
        path = self.frozen/freeze.SEAL
        lock = bench.load(path)
        path.chmod(0o600)
        del lock["seal_sha256"]
        for field in ("validation_selection", "step", "revision", "initialization", "quotas"):
            altered = {k: v for k, v in lock.items() if k != field}
            altered["seal_sha256"] = freeze.digest(freeze.canonical(altered))
            write(path, altered)
            with self.subTest(field=field), self.assertRaises(ValueError), patch.object(
                    freeze, "read_source", side_effect=AssertionError("early input access")):
                self.assemble()


if __name__ == "__main__":
    unittest.main()
