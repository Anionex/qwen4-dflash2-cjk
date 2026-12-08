"""Mac accounting and decode-audit checks without loading Metal or model weights."""
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mac_bench import collect, draft_layout, sample
from mac_report import pooled, report


def row(mode, *, trial=1, ids=(3, 4), seconds=1.0):
    return dict(id="x", lang="zh", scenario="q", mode=mode, trial=trial, prompt=8,
                input_sha256="input", output_ids=list(ids), output=len(ids), cycles=1,
                proposed=0 if mode == "ar" else 1, accepted=0, e2e_s=seconds, decode_s=seconds/2)


class MacBenchTest(unittest.TestCase):
    def test_raw_bf16_header(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)/"model.safetensors"
            for dtype in ("BF16", "I8"):
                data = json.dumps(dict(weight=dict(shape=[2, 3], dtype=dtype))).encode()
                path.write_bytes(struct.pack("<Q", len(data)) + data)
                if dtype == "BF16":
                    self.assertEqual(draft_layout(path), {"weight": [2, 3]})
                else:
                    with self.assertRaises(ValueError):
                        draft_layout(path)

    def test_preregistration_is_order_independent(self):
        rows = [dict(id=f"{lang}-{i}", lang=lang, prompt=str(i), scenario=str(i % 7) if lang != "code" else "coding")
                for lang in ("zh", "ja", "ko", "en", "code") for i in range(40 if lang == "zh" else 15)]
        result = sample(rows, 12)
        self.assertEqual(result, sample(rows[::-1], 12))
        self.assertEqual(len(result), 60)
        for lang in ("zh", "ja", "ko", "en", "code"):
            group = [r for r in result if r["lang"] == lang]
            self.assertEqual(len(group), 12)
            self.assertEqual(len({r["scenario"] for r in group}), 1 if lang == "code" else 7)
        for bad in [rows[:40], rows + rows[:1], []]:
            with self.assertRaises(ValueError):
                sample(bad, 12)

    def test_timing_and_repeatability(self):
        x = row("ar")
        y = row("original", ids=(3, 6), seconds=2.0)
        z = row("original", trial=2, seconds=4.0)
        r = report([x, y, row("ar", trial=2), z])
        m = r["groups"]["lang/zh"]["original"]
        self.assertAlmostEqual(m["pooled"]["e2e_tps"], 4/6)
        self.assertAlmostEqual(m["e2e_tps"]["mean"], .75)
        self.assertEqual(m["pooled"]["al"], 2)
        self.assertEqual(m["outputs_equal_to_ar"], 1)
        self.assertEqual(m["repeats_equal_to_first"], 0)
        self.assertEqual(r["greedy_differences_vs_ar"][0]["first_diff"], 1)
        self.assertEqual(r["differences_vs_first_trial"][0]["mode"], "original")
        self.assertIsNone(pooled([x])["al"])
        for invalid in ([x, y, y], [x, y, z], [x, dict(y, input_sha256="different")],
                        [x, y, dict(y, trial=2, id="z"), row("ar", trial=2)]):
            with self.assertRaises(ValueError):
                report(invalid)

    def test_audit_records_paired_scores_only(self):
        x = row("ar")
        y = row("mtp", ids=(3, 8))
        for r, token, runner in ((x, 4, 8), (y, 8, 4)):
            r["greedy_audit"] = [dict(pos=9, token=token, runner=runner, score=12., runner_score=11.75)]
        audit = report([x, y], audit=True)
        self.assertNotIn("groups", audit)
        self.assertEqual(audit["retained_rows_checked"], 2)
        self.assertEqual(audit["equal_prefix_score_pairs"], 1)
        self.assertEqual(audit["matching_exported_top_two"], 0)
        first = audit["greedy_differences_vs_ar"][0]
        self.assertEqual(first["ar_scores"]["margin"], .25)
        self.assertTrue(first["swapped_top_two"])
        y["greedy_audit"][0]["pos"] += 1
        with self.assertRaises(ValueError):
            report([x, y], audit=True)

    def test_mode_must_really_run_and_maximize(self):
        p = dict(id="x", lang="zh", scenario="q", input_ids=[42], input_sha256="a")
        stats = ("request=0\naudit pos=2 id=4 score=2.0 runner=5 runner_score=1.0\n"
                 "audit pos=3 id=5 score=2.0 runner=4 runner_score=1.0\n"
                 "e2e_s=1.0 prompt=1 output=3 cycles=2 proposed=0 accepted=0 "
                 "head_prefill_s=0.0 prefill_s=0.4 decode_s=0.6\n")
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/"0.ids").write_text("3 4 5\n")
            (folder/"trial.log").write_text(stats)
            self.assertEqual(collect(folder, [p], "ar", 1, 3, True), [])  # Excluded warmup
            for mode in ("mtp", "original", "incoai", "tc", "onpolicy", "cjk"):
                with self.assertRaises(ValueError):
                    collect(folder, [p], mode, 1, 3, True)
            with self.assertRaises(ValueError):
                collect(folder, [p], "ar", 1, 3, False)
            for changed in (stats.replace("id=4", "id=6"), stats.replace("pos=3", "pos=4"),
                            stats.replace("runner_score=1.0", "runner_score=9.0")):
                (folder/"trial.log").write_text(changed)
                with self.assertRaises(ValueError):
                    collect(folder, [p], "ar", 1, 3, True)


if __name__ == "__main__":
    unittest.main()
