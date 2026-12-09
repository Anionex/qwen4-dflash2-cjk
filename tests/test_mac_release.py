"""Synthetic private ledgers only. No model, inference, tokenizer or test prompts."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import freeze
import mac_release as release
from common import ROOT, atomic_json, read_rows, token_hash
from mac_report import report


def seal(root, panel="initial"):
    candidate = root/"synthetic-model"
    candidate.mkdir()
    (candidate/freeze.MODEL).write_bytes(b"synthetic BF16 fixture")
    atomic_json(candidate/freeze.CONFIG, dict(architectures=["DFlash2DraftModel"], block_size=8))
    selection = root/"selection.json"
    atomic_json(selection, dict(candidate_sha256=freeze.sha(candidate/freeze.MODEL),
                                config_sha256=freeze.sha(candidate/freeze.CONFIG), split="validation"))
    args = SimpleNamespace(step=5, revision="a"*40, subset=[], out=root/"frozen", init="incoai", panel=panel,
                           candidate=candidate, selection=selection)
    freeze.seal(args)
    return args.out


def fixture(root, name, frozen, quota):
    dest = root/release.SOURCES[name]
    dest.mkdir()
    plan = release.load(ROOT/"evidence/mac-preflight/linear/public-draft-audit/plan.json")
    audit, public = name == "audit", name == "public"
    locked = freeze.read_seal(frozen)
    modes = release.PUBLIC if public else release.MAIN
    for field in ("drafts", "draft_revisions", "draft_config_sha256"):
        plan[field] = {k: v for k, v in plan[field].items() if k in modes}
    plan["drafts"]["cjk"] = locked["candidate_sha256"]
    plan["draft_config_sha256"]["cjk"] = locked["config_sha256"]
    items = [dict(id=f"synthetic-{lang}-{i}", lang=lang, scenario=f"fixture-{i%2}", benchmark="fake")
             for lang in release.LANGS for i in range(quota)]
    hashes = {item["id"]: freeze.digest(item["id"].encode()) for item in items}
    plan.update(final=name == "main", audit=audit, modes=modes, repeats=1 if audit else 3,
                per_lang=quota if name == "main" else 0, prompt_hashes=[plan["prompt_hashes"][0], *hashes.values()])
    if not audit:
        plan["input_sha256"] = "e"*64 if public else locked["sources"]["original"]["sha256"]
    if public:
        atomic_json(dest/"selection.json", dict(items=items, modes=modes, source_sha256=locked["sources"]["public"]["sha256"],
                    salt=release.SALT, per_lang=quota, selected_sha256=plan["input_sha256"],
                    script_sha256="a"*64, supplement=True))
    atomic_json(dest/"plan.json", plan)
    rows = []
    for trial in range(1, plan["repeats"]+1):
        active = {1: modes, 2: modes[::-1], 3: modes[1:] + modes[:1]}[trial]
        for mode in active:
            for x in items[::-1] if trial == 2 else items:
                n, accepted, proposed = {"ar": (3, 0, 0), "mtp": (2, 1, 4)}.get(mode, (1, 2, 5))
                ids = [5, 8, 9, 248046]
                if x["lang"] == "en" and mode == "cjk" and trial == 3:
                    ids[1] += 1
                seconds = 1.1 if mode == "cjk" and x["lang"] == "code" else 1.0
                r = dict(id=x["id"], lang=x["lang"], scenario=x["scenario"], input_sha256=hashes[x["id"]],
                         prompt=42, mode=mode, trial=trial, output=4, output_ids=ids, output_sha256=token_hash(ids),
                         cycles=n, accepted=accepted, proposed=proposed, e2e_s=seconds, prefill_s=.4, decode_s=.6,
                         head_prefill_s=.05 if mode == "mtp" else 0, private_note="not public")
                if audit:
                    r["greedy_audit"] = [dict(pos=43+i, token=token, runner=6, score=3., runner_score=2.)
                                         for i, token in enumerate(ids[1:])]
                rows.append(r)
    (dest/"raw.jsonl").write_text("".join(json.dumps(row)+"\n" for row in rows))
    atomic_json(dest/"summary.json", report(rows, audit))


class MacReleaseTest(unittest.TestCase):
    def test_independent_panel(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            frozen = seal(home, panel="independent")
            for name, count in (("audit", 1), ("main", 10), ("public", 4)):
                fixture(home, name, frozen, count)
            report = release.package(home, home/"report", frozen, draws=0)
            self.assertEqual([report[s]["calls"] for s in ("audit", "main", "public")], [25, 750, 420])
            plan = release.load(home/"final/plan.json")
            atomic_json(home/"final/plan.json", dict(plan, input_sha256=release.SEALED))
            with self.assertRaisesRegex(ValueError, "source commitment"):
                release.package(home, home/"bad", frozen, draws=0)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.candidate = seal(self.base)
        self.out = self.base/"release"
        for name, quota in (("audit", 1), ("main", 12), ("public", 3)):
            fixture(self.base, name, self.candidate, quota)

    def test_verified_package_and_regressions(self):
        result = release.package(self.base, self.out, self.candidate, draws=20)
        self.assertEqual(result, release.verify(self.out))
        self.assertEqual([result[k]["calls"] for k in release.SOURCES], [25, 900, 315])
        self.assertEqual(result["audit"]["matching_exported_top_two"], 60)
        main = result["main"]["groups"]
        self.assertAlmostEqual(main["lang/code"]["candidate_vs"]["original"]["speed_delta_pct"], -100/11)
        self.assertAlmostEqual(main["all"]["metrics"]["cjk"]["al"], 4)
        self.assertIsNone(main["all"]["metrics"]["ar"]["al"])
        self.assertEqual(main["lang/en"]["metrics"]["cjk"]["output_differences_vs_ar"], 12)
        self.assertEqual(main["lang/en"]["metrics"]["cjk"]["differences_vs_first_trial"], 12)
        self.assertIn("tc", result["public"]["groups"]["benchmark/fake"]["candidate_vs"])
        body = (self.out/"audit/raw.jsonl").read_text()
        for key in ("private_note", "output_ids", "input_ids", "greedy_audit", '"prompt":'):
            self.assertNotIn(key, body)
        self.assertEqual(max(r["first_diff_vs_ar"] or 0 for r in read_rows(self.out/"main/raw.jsonl")), 1)
        (self.out/"results.md").write_text("wrong")
        with self.assertRaisesRegex(ValueError, "hashes changed"):
            release.verify(self.out)

    def test_corrupt_counts_and_changed_engine(self):
        path = self.base/"public/plan.json"
        p = release.load(path)
        atomic_json(path, dict(p, hardware="other"))
        with self.assertRaisesRegex(ValueError, "shared engine"):
            release.package(self.base, self.out, self.candidate, draws=0)
        self.assertFalse(self.out.exists())
        result = release.package(self.base, self.out, self.candidate, main_only=True, draws=0)
        self.assertFalse(result["public_supplement"])
        plan = release.load(self.out/"main/plan.json")
        rows = list(read_rows(self.out/"main/raw.jsonl"))
        for change in (dict(cycles=7), dict(input_sha256="2"*64), dict(decoded_text="secret"),
                       dict(head_prefill_s=1.0), dict(e2e_s=.4), dict(first_diff_vs_ar=1)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                release.check_rows([dict(rows[0], **change), *rows[1:]], plan, 12)
        with self.assertRaisesRegex(ValueError, "reordered"):
            release.check_rows(rows[:-1], plan, 12)
        with self.assertRaises(FileExistsError):
            release.package(self.base, self.out, self.candidate, draws=0)

    def test_single_token_does_not_affect_verified_al(self):
        r = dict(id="A", mode="cjk", trial=1, e2e_s=1, output=4, output_sha256="a", cycles=2,
                 accepted=1, proposed=5, decode_s=.5)
        e = dict(r, id="B", output=1, cycles=0, accepted=0, proposed=0)
        stats = release.measures([r, e], {("A", 1): "a", ("B", 1): "a"})
        self.assertEqual(stats["al"], 2.5)
        self.assertEqual(stats["verified_al"], 2.)
        self.assertEqual(stats["decode_only_al"], 1.5)


if __name__ == "__main__":
    unittest.main()
