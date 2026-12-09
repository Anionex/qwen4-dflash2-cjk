"""Synthetic greedy ledgers and generation metadata. No model or GPU required."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench
import parity_probe as probe
from test_bench import FakeEngine, Tokenizer


class TraceEngine(FakeEngine):
    def __init__(self, **server):
        self.server = server
        width = server.get("speculative_dflash_block_size", 0)
        super().__init__(width, drift=bool(width))

    def get_server_info(self):
        return dict(self.server, speculative_num_draft_tokens=self.width)

    def shutdown(self):
        pass

    def generate(self, input_ids, sampling_params, **args):
        result = super().generate(input_ids, sampling_params)
        if args:
            assert args == dict(return_logprob=True, logprob_start_len=len(input_ids),
                                token_ids_logprob=[44,54], top_logprobs_num=2)
            chosen, top, pair = [], [], []
            for t in result["output_ids"]:
                chosen.append((-.2, t, None))
                top.append([(-.2, t, None), (-.25, 98-t, None)])
                pair.append(sorted(top[-1], key=lambda x: x[1]))
            result["meta_info"].update(output_token_logprobs=chosen, output_top_logprobs=top,
                                       output_token_ids_logprobs=pair)
        return result


class ParityTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root/"parity"
        self.modes = ["ar", "candidate"]
        (self.root/"servers").mkdir()
        self.prompts = self.root/"synthetic.jsonl"
        self.prompts.write_text('{"id":"fixture","lang":"zh","scenario":"qa","prompt":"synthetic"}\n')

    def ledger(self, mode, split="validation"):
        file = self.root/"servers"/f"{mode}.json"
        server = dict(model_path="teacher")
        if mode != "ar":
            d = self.root/"fixture-draft"
            d.mkdir(exist_ok=True)
            (d/"model.safetensors").write_bytes(b"fixture")
            (d/"config.json").write_text("{}")
            server.update(speculative_algorithm="DFLASH", speculative_draft_model_path=str(d),
                          speculative_dflash_block_size=4)
        bench.atomic_json(file, server)
        args = bench.args_for(["--server", str(file), "--mode", mode, "--out", str(self.root),
                               "--split", "validation", "--prompts", str(self.prompts),
                               "--max-new-tokens", "6", "--repeats", "2"])
        server, kind, draft, cfg = bench.configure(args, None)
        engine = TraceEngine(**server)
        resolved, width = bench.inspect_engine(engine, server, kind)
        identity = dict(mode=mode, split=split, server_json_sha256=bench.sha(file),
                        prompts_sha256=bench.sha(self.prompts), target=bench.LOCK["teacher"]["revision"],
                        width=width, hardware={}, algorithm=kind, resolved=resolved,
                        draft_sha256=draft, draft_config_sha256=cfg)
        bench.run_phase(args, "greedy", engine, Tokenizer(), identity)

    def test_end_to_end_same_prefix_and_bare_control(self):
        for m in self.modes:
            self.ledger(m)
        plan, _, _ = probe.prepare(self.root, self.modes, 2)
        self.assertEqual(plan["counts"]["candidate"]["token_mismatch_rows"], 2)
        self.assertEqual(len(plan["cases"]), 1)
        case = plan["cases"][0]
        self.assertEqual((case["pair"], case["position"], case["prefix_tokens"]), ([44,54], 5, 8))
        with patch.dict(sys.modules, {"sglang": SimpleNamespace(Engine=TraceEngine)}), \
                patch.object(bench, "engine_sources", return_value={}), \
                patch.object(bench, "hardware", return_value={}), patch.object(bench, "check_target"):
            for m in self.modes:
                argv = ["run", "--root", str(self.root), "--out", str(self.out), "--modes", *self.modes, "--mode", m]
                self.assertEqual(probe.main(argv), 0)
                path = self.out/f"probe-{m}.json"
                before = path.read_bytes()
                self.assertEqual(probe.main(argv), 0)
                self.assertEqual(path.read_bytes(), before)
                self.assertNotIn(b"input_ids", before)
            self.assertEqual(probe.main(["report", "--out", str(self.out), "--modes", *self.modes]), 0)
        report = bench.load(self.out/"parity.json")
        self.assertEqual(report["own_nonmax"], 0)
        self.assertEqual(report["outcomes"], {"target_order_reversed": 1})
        sides = report["findings"][0]["sides"]
        for i, name in enumerate(self.modes):
            side = sides[name]
            self.assertTrue(side["control_reproduced"])
            self.assertEqual(side["traced_reproduced"], 2)
            self.assertEqual(side["distinct_traced_outputs"], 1)
            self.assertAlmostEqual(side["aligned_scores"][0]["baseline_minus_peer"], .05*(-1)**i)
            self.assertEqual(side["prefix_prefill"]["emitted"], case["pair"][i])

    def test_own_nonmaximum_and_exact_tie(self):
        reply = dict(output_ids=[54], meta_info=dict(output_token_logprobs=[(-.4,54,None)],
            output_top_logprobs=[[(-.1,44,None),(-.4,54,None)]],
            output_token_ids_logprobs=[[(-.1,44,None),(-.4,54,None)]]))
        audit = probe.scores(reply, [44,54], 0)
        self.assertEqual(len(audit["nonmax"]), 1)
        self.assertAlmostEqual(audit["focus"]["deficit"], .3)
        for k in ("output_top_logprobs", "output_token_ids_logprobs"):
            reply["meta_info"][k][0][0] = (-.4,44,None)
        tied = probe.scores(reply, [44,54], 0)
        self.assertEqual(tied["nonmax"], [])
        self.assertEqual(tied["near_ties"], 1)
        reply["meta_info"]["output_token_logprobs"][0] = (-.4, 44, None)
        with self.assertRaisesRegex(ValueError, "misaligned"):
            probe.scores(reply, [44,54], 0)
        reply["meta_info"]["output_top_logprobs"] = []
        with self.assertRaisesRegex(ValueError, "missing"):
            probe.scores(reply, [44,54], 0)

    def test_changed_prefix_is_excluded(self):
        row = dict(input_ids=[1,2], output_ids=[99,54], params=bench.params("greedy", 2))
        case = dict(pair=[44,54], position=1, prefix_sha256=bench.token_hash([1,2,99]))
        result = probe.replay(TraceEngine(speculative_dflash_block_size=4), case, row, 4, 2, 3)
        self.assertEqual(result["control"]["first_change"], 0)
        self.assertFalse(any(t["aligned"] for t in result["traced"]))
        plan = dict(modes=self.modes, cases=[dict(case, peer="candidate")])
        records = {name: dict(mode=name, completed=True, repeats=2, plan=plan, results={"0": result})
                   for name in self.modes}
        self.assertEqual(probe.summarize(records, self.modes)["outcomes"], {"prefix_changed": 1})
        self.assertEqual(probe.first_diff([1,2], [1,2,3]), 2)
        self.assertIsNone(probe.first_diff([1,2], [1,2]))

    def test_flores_keeps_diagnostic_label(self):
        for mode in self.modes:
            self.ledger(mode, "flores200_diagnostic")
        plan, _, _ = probe.prepare(self.root, self.modes, 2)
        self.assertEqual(plan["split"], "flores200_diagnostic")

    def test_refuse_mixed_splits(self):
        self.ledger("ar")
        self.ledger("candidate", "flores200_diagnostic")
        with self.assertRaisesRegex(ValueError, "mixed diagnostic panels"):
            probe.prepare(self.root, self.modes, 2)

    def test_refuse_test_ledger_before_raw_read(self):
        folder = self.root/"ar/greedy"
        folder.mkdir(parents=True)
        bench.atomic_json(folder/"manifest.json", dict(split="test", mode="ar", phase="greedy"))
        with patch.object(probe, "completed", side_effect=AssertionError("must not open raw data")):
            with self.assertRaisesRegex(ValueError, "validation"):
                probe.prepare(self.root, self.modes, 2)


if __name__ == "__main__":
    unittest.main()
