"""Hardware-free checks for SGLang call accounting, report grouping and safe restarts."""
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import bench
import bench_report as report
import servers


class Tokenizer:
    vocab_size = 248320

    def apply_chat_template(self, messages, **kwargs):
        return [7, len(messages[0]["content"]), 9]


class FakeEngine:
    def __init__(self, width, drift=False, crash=None, stop_at=None):
        self.width = width
        self.drift = drift
        self.crash = crash
        self.stop_at = stop_at
        self.calls = 0

    def get_server_info(self):
        return dict(**bench.FIXED, model_path="teacher", speculative_algorithm="DFLASH",
                    speculative_draft_model_path="draft",
                    speculative_use_block_verification=True,
                    speculative_num_draft_tokens=self.width, speculative_draft_kv_cache_dtype="bf16")

    def generate(self, input_ids, sampling_params):
        if isinstance(sampling_params, list):
            return [self.generate(ids, params) for ids, params in zip(input_ids, sampling_params)]
        self.calls += 1
        if self.calls == self.crash:
            raise RuntimeError("simulated interruption")
        n = sampling_params["max_new_tokens"]
        stop = self.stop_at and not sampling_params["ignore_eos"] and self.stop_at <= n
        if stop:
            n = self.stop_at
        meta = dict(id=str(self.calls), finish_reason={"type": "length", "length": n},
                    completion_tokens=n, prompt_tokens=len(input_ids), cached_tokens=0,
                    num_retractions=0, first_token_latency=0.005)
        if self.width and n > 1:
            emitted = min(self.width, 3)
            verifies = math.ceil((n-1) / emitted)
            meta.update(spec_verify_ct=verifies, spec_accept_length=n/verifies,
                        spec_num_correct_drafts=verifies*(emitted-1),
                        spec_num_proposed_drafts=verifies*(self.width-1),
                        spec_accept_rate=(emitted-1)/(self.width-1),
                        spec_correct_drafts_histogram=[0]*(emitted-1)+[verifies])
        tokens = [44] * n
        if sampling_params["temperature"] > 0:
            tokens[-1] += self.calls % 3
        if self.drift:
            tokens[-1] += 10
        if stop:
            tokens[-1] = 248046
            meta["finish_reason"] = dict(type="stop", matched=tokens[-1])
        return {"output_ids": tokens, "meta_info": meta}


class BenchTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.prompts = self.root/"synthetic.jsonl"
        self.prompts.write_text("".join(json.dumps(dict(id=k, lang=k, scenario="qa",
                                                       prompt="test "+k))+"\n"
                                        for k in ["zh", "ja", "ko", "en", "code"]))
        self.server = self.root/"server.json"
        self.server.write_text(json.dumps({"model_path":"teacher"}))

    def args(self, mode="candidate", *args):
        return bench.args_for(["--server", str(self.server), "--prompts", str(self.prompts),
                               "--mode", mode, "--out", str(self.root), "--draws", "12",
                               "--max-new-tokens", "16", "--split", "validation", *args])

    def phase(self, mode, phase, engine, *args):
        a = self.args(mode, *args)
        meta = dict(width=engine.width, mode=mode, split=a.split, prompts_sha256=bench.sha(a.prompts),
                    freeze=None, target="revision", hardware={}, resolved=bench.FIXED)
        bench.run_phase(a, phase, engine, Tokenizer(), meta)

    def test_named_drafts(self):
        from servers import named_drafts, server
        draft = self.root/"export"
        draft.mkdir()
        spec = f"B50={draft}"
        with self.assertRaisesRegex(ValueError, "missing"):
            named_drafts([spec])
        for name in ("model.safetensors", "config.json"):
            (draft/name).touch()
        self.assertEqual(named_drafts([spec]), [("B50", draft)])
        self.assertEqual(server("candidate", draft, width=8)["speculative_dflash_block_size"], 8)
        for label in ("ar", "InCoai", "../foo", "candidate", "b50"):
            with self.assertRaisesRegex(ValueError, "reserved"):
                named_drafts([spec, f"{label}={draft}"])

    def test_single_request_example(self):
        import infer
        from servers import server
        cfg = server("candidate", self.root/"serving", ctx=32768, width=8, prefill=-1,
                     draft_backend="flashinfer")
        tok = Tokenizer()
        tok.decode = lambda ids, skip_special_tokens: str(len(ids)) if skip_special_tokens else None
        e = FakeEngine(8)
        e.get_server_info = lambda: dict(cfg, speculative_num_draft_tokens=e.width)
        job = infer.request(tok, "请介绍潮汐。", 16)
        message, audit = infer.generate(e, tok, job, cfg)
        self.assertEqual((message, audit["verify"]), ("16", 5))
        self.assertEqual(e.calls, 1)
        self.assertFalse(job["params"]["ignore_eos"])
        for prompt, limit in [("中文", 32758), ("", 1), ("한글", 0)]:
            with self.assertRaises(ValueError):
                infer.request(tok, prompt, limit)
        e.width = 4
        with self.assertRaisesRegex(RuntimeError, "width"):
            infer.generate(e, tok, job, cfg)

    def test_common_full_prefill(self):
        from servers import server
        for mode in ("ar", "mtp", "incoai", "candidate", "dmtp", "dmtpft", "heretic"):
            cfg = server(mode, "export", width=8, prefill=-1, moe="marlin", draft_backend="flashinfer")
            self.assertEqual(cfg["chunked_prefill_size"], -1)
            self.assertEqual(cfg["max_prefill_tokens"], cfg["context_length"])
            self.assertEqual(cfg["moe_runner_backend"], "marlin")
            self.assertNotIn("enable_deterministic_inference", cfg)
            self.assertNotIn("disable_overlap_schedule", cfg)
            changed = server(mode, "export", width=8, prefill=-1, moe="marlin", draft_backend="flashinfer",
                             deterministic=True, synchronous=True)
            self.assertEqual(changed, {**cfg, "enable_deterministic_inference": True,
                                       "disable_overlap_schedule": True})
            if mode not in ("ar", "mtp"):
                self.assertEqual(cfg["speculative_draft_attention_backend"], "flashinfer")

    def test_resume_after_complete_sample_advances_shared_stream(self):
        kwargs = ("--phase", "all")
        first = FakeEngine(8)
        self.phase("candidate", "sample", first, *kwargs)
        count = first.calls
        self.assertGreater(count, 0)
        ledger = self.root/"candidate/sample/raw.jsonl"
        sha = bench.sha(ledger)
        first.crash = count + 5
        with self.assertRaisesRegex(RuntimeError, "interruption"):
            self.phase("candidate", "distribution", first, *kwargs)
        resumed = FakeEngine(8)
        self.phase("candidate", "sample", resumed, *kwargs)
        self.assertEqual(resumed.calls, count)
        self.assertEqual(bench.sha(ledger), sha)
        self.phase("candidate", "distribution", resumed, *kwargs)
        rows = [json.loads(s) for s in (self.root/"candidate/distribution/raw.jsonl").read_text().splitlines()]
        self.assertEqual(resumed.calls, count + len(rows))
        self.assertEqual([int(r["meta"]["id"]) for r in rows], list(range(count+1, resumed.calls+1)))
        finished = FakeEngine(8)
        self.phase("candidate", "sample", finished, *kwargs)
        self.assertEqual(finished.calls, 0)

    def test_restart_and_summaries(self):
        for phase in bench.PHASES:
            self.phase("ar", phase, FakeEngine(0))
            self.phase("mtp", phase, FakeEngine(4))
            with self.assertRaisesRegex(RuntimeError, "interruption"):
                self.phase("candidate", phase, FakeEngine(8, drift=True, crash=7))
            self.phase("candidate", phase, FakeEngine(8, drift=True))
            noop = FakeEngine(8)
            self.phase("candidate", phase, noop)
            self.assertEqual(noop.calls, 0)
            result = report.compare(self.root, ["ar","mtp","candidate"], phase,
                                    "ar", "candidate", 100)
            if phase == "distribution":
                self.assertEqual(len(result["tests"]), 12)
                self.assertEqual({v["slot"] for v in result["tests"]},
                                 {"prefill", "post_prefill", "joint"})
                continue
            self.assertFalse(result["settings_differences"])
            groups = result["groups"]
            self.assertIn("en/qa", groups)
            self.assertIn("code", groups)
            self.assertEqual(groups["all"]["metrics"]["candidate"]["al"], 16/5)
            self.assertEqual(groups["all"]["candidate_vs"]["mtp"]["al_delta_pct"], 0)
            self.assertIsNone(groups["all"]["metrics"]["ar"]["al"])
            if phase == "greedy":
                self.assertEqual(groups["all"]["metrics"]["ar"]["requests"], 15)
                self.assertEqual(result["greedy_parity"]["mtp"]["identical"], 15)
                self.assertEqual(result["greedy_parity"]["candidate"]["identical"], 0)
                self.assertEqual(result["greedy_parity"]["candidate"]["mismatches"][0]["first_difference"], 15)
        with self.assertRaisesRegex(ValueError, "cannot mix"):
            self.phase("candidate", "greedy", FakeEngine(8), "--repeats", "2")
        raw = self.root/"ar/greedy/raw.jsonl"
        raw.write_text(raw.read_text()+"\n")
        with self.assertRaisesRegex(ValueError, "checksum"):
            report.completed(raw.parent)

    def test_boundaries_and_guardrails(self):
        e = FakeEngine(8)
        for n in [1, 2, 3, 8, 9, 127, 128]:
            row = bench.generate(e, dict(input_ids=[24], params=bench.params("greedy", n)), 2, "s")
            audit = bench.check_counts(row, 8)
            self.assertEqual(audit["verify"], math.ceil((n-1)/3))
            self.assertEqual(audit["truncated_tail"], (1-n) % 3)
        row["meta"]["spec_correct_drafts_histogram"][0] = 42
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            bench.check_counts(row, 8)
        ar = bench.generate(FakeEngine(0), dict(input_ids=[1], params=bench.params("greedy", 8)), 2, "s")
        with self.assertRaisesRegex(ValueError, "verification count"):
            bench.check_counts(ar, 8)
        settings, width = bench.inspect_engine(e, {"model_path": "teacher",
                                                   "speculative_draft_model_path": "draft"}, "DFLASH")
        self.assertEqual(width, 8)
        with self.assertRaisesRegex(RuntimeError, "silently disabled"):
            bench.inspect_engine(e, {}, "EAGLE")
        with patch.dict("os.environ", {"SGLANG_SIMULATE_ACC_LEN": "4"}):
            with self.assertRaisesRegex(ValueError, "simulated"):
                bench.configure(self.args("ar"), None)

    def test_requested_verification_width(self):
        for n in (4, 8):
            for request in (dict(speculative_dflash_block_size=n), dict(speculative_num_draft_tokens=n),
                            dict(speculative_dflash_block_size=n, speculative_num_draft_tokens=n)):
                self.assertEqual(bench.inspect_engine(FakeEngine(n), request, "DFLASH")[1], n)
                with self.assertRaisesRegex(RuntimeError, "verification width"):
                    bench.inspect_engine(FakeEngine(12-n), request, "DFLASH")
        with self.assertRaisesRegex(ValueError, "matching requested width"):
            bench.dflash_width(dict(speculative_dflash_block_size=4, speculative_num_draft_tokens=8))
        with self.assertRaisesRegex(ValueError, "matching requested width"):
            bench.dflash_width(dict(speculative_num_draft_tokens=3))
        mtp = FakeEngine(4)
        actual = dict(mtp.get_server_info(), speculative_algorithm="EAGLE",
                      speculative_use_rejection_sampling=True)
        with patch.object(mtp, "get_server_info", return_value=actual):
            with self.assertRaisesRegex(RuntimeError, "MTP verification width"):
                bench.inspect_engine(mtp, dict(speculative_num_draft_tokens=8), "EAGLE")

    def test_batched_counter_probe(self):
        for width in (0, 4, 8):
            proof = {}
            one, nine = bench.counter_probe(FakeEngine(width), Tokenizer(), width, 2, proof)
            self.assertEqual(proof["requests"], [one, nine])
            self.assertEqual(one["audit"]["verify"], 0)
            self.assertEqual(nine["audit"]["verify"], 3 if width else 0)
            self.assertNotEqual(one["meta"]["id"], nine["meta"]["id"])
            self.assertNotIn("input_ids", one)
        with self.assertRaisesRegex(ValueError, "verification count"):
            bench.counter_probe(FakeEngine(0), Tokenizer(), 8, 2)
        a = bench.args_for(["--server", str(self.server), "--mode", "ar",
                            "--split", "validation", "--out", str(self.root), "--probe-only"])
        self.assertIsNone(a.prompts)

    def test_weights_visible_to_the_serving_loader(self):
        teacher, draft = self.root/"target-shards", self.root/"draft-shards"
        teacher.mkdir()
        draft.mkdir()
        for name in servers.LOCK["teacher"]["files"]:
            if name.endswith(".safetensors"):
                (teacher/name).touch()
        (draft/"model.safetensors").touch()
        (draft/"transfer.safetensors.part").touch()
        cfg = dict(model_path=str(teacher), speculative_draft_model_path=str(draft))
        servers.check_files(cfg)
        (draft/"uploaded.safetensors").touch()
        with self.assertRaisesRegex(ValueError, "unexpected.*uploaded"):
            servers.check_files(cfg)
        servers.check_files(dict(model_path=str(teacher)))
        next(teacher.glob("*.safetensors")).unlink()
        with self.assertRaisesRegex(ValueError, "missing.*model-"):
            servers.check_files(cfg)

    def test_locked_bf16_baselines_and_frozen_candidate(self):
        folder = self.root/"synthetic-draft"
        folder.mkdir()
        weights, config = folder/"model.safetensors", folder/"config.json"
        weights.write_bytes(b"draft bytes")
        config.write_text("{}")
        files = {p.name: dict(bytes=p.stat().st_size, sha256=bench.sha(p)) for p in (weights, config)}
        freeze = dict(candidate_sha256="a"*64)
        server = dict(model_path="teacher", speculative_algorithm="DFLASH",
                      speculative_draft_model_path=str(folder))
        bench.atomic_json(self.server, server)
        with patch.dict(bench.LOCK, {k: dict(files=files) for k in ("tc", "onpolicy", "added", "dmtp")}):
            for alias in ("tc", "onpolicy", "added"):
                _, kind, digest, cfg = bench.configure(self.args(alias), freeze)
                self.assertEqual((kind, digest, cfg), ("DFLASH", bench.sha(weights), bench.sha(config)))
            bench.atomic_json(self.server, dict(server, speculative_num_draft_tokens=4))
            self.assertEqual(bench.configure(self.args("tc"), freeze)[0]["speculative_dflash_block_size"], 4)
            with self.assertRaisesRegex(ValueError, "DMTP dual-anchor"):
                bench.configure(self.args("dmtp"), freeze)
            bench.atomic_json(self.server, server)
            with self.assertRaisesRegex(ValueError, "frozen candidate"):
                bench.configure(self.args("unlocked"), freeze)
            config.write_text("[]")
            with self.assertRaisesRegex(ValueError, "serving config"):
                bench.configure(self.args("tc"), freeze)
            weights.write_bytes(b"wrong bytes")
            with self.assertRaisesRegex(ValueError, "wrong weights"):
                bench.configure(self.args("onpolicy"), dict(candidate_sha256=bench.sha(weights)))
            del files["config.json"]
            with self.assertRaisesRegex(ValueError, "incomplete draft lock"):
                bench.configure(self.args("added"), None)
            bench.atomic_json(self.server, dict(model_path="teacher"))
            with self.assertRaisesRegex(ValueError, "mode disagrees"):
                bench.configure(self.args("onpolicy"), freeze)

    def test_nested_locked_baseline(self):
        repo = self.root/"eight"
        subdir = "dflash2-v6-8L-Large-b8"
        folder = repo/subdir
        folder.mkdir(parents=True)
        files = {"config.json": dict(bytes=123, sha256="a"*64)}
        for name, body in (("model.safetensors", b"nested draft"), ("config.json", b"{}")):
            path = folder/name
            path.write_bytes(body)
            files[f"{subdir}/{name}"] = dict(bytes=len(body), sha256=bench.sha(path))
        with patch.dict(bench.LOCK, {"eight": dict(files=files)}):
            for target in (repo, folder):
                bench.atomic_json(self.server, dict(model_path="teacher", speculative_algorithm="DFLASH",
                                                   speculative_draft_model_path=str(target)))
                server, _, digest, config = bench.configure(self.args("eight"), dict(candidate_sha256="b"*64))
                self.assertEqual(server["speculative_draft_model_path"], str(folder))
                self.assertEqual(digest, bench.sha(folder/"model.safetensors"))
                self.assertEqual(config, bench.sha(folder/"config.json"))
            files["other/model.safetensors"] = files[f"{subdir}/model.safetensors"]
            with self.assertRaisesRegex(ValueError, "ambiguous"):
                bench.configure(self.args("eight"), None)
            del files["other/model.safetensors"], files[f"{subdir}/config.json"]
            with self.assertRaisesRegex(ValueError, "incomplete draft lock"):
                bench.configure(self.args("eight"), None)

    def test_natural_eos_checks_and_one_token(self):
        for n in (1, 2, 3, 8, 9, 16, 17):
            job = dict(input_ids=[1], params=bench.params("greedy", 16, True))
            row = bench.generate(FakeEngine(8, stop_at=n), job, 2, "s")
            audit = bench.check_counts(row, 8)
            self.assertEqual(row["meta"]["finish_reason"]["type"], "stop" if n <= 16 else "length")
            self.assertEqual(audit["verify"], math.ceil((min(n, 16)-1)/3))
            self.assertEqual(audit["truncated_tail"], (1-min(n, 16)) % 3)
            if n <= 16:
                row["output_ids"][-1] = row["meta"]["finish_reason"]["matched"] = 248044
                bench.check_counts(row, 8)
                row["output_ids"][-1] = row["meta"]["finish_reason"]["matched"] = 50
                with self.assertRaisesRegex(ValueError, "finish"):
                    bench.check_counts(row, 8)
        for fault in ("length", "early-eos", "fixed", "incomplete", "missing-rate"):
            job = dict(input_ids=[1], params=bench.params("greedy", 16, True))
            row = bench.generate(FakeEngine(8, stop_at=3), job, 2, "s")
            if fault == "length":
                row["meta"]["finish_reason"] = dict(type="length", length=3)
            elif fault == "early-eos":
                row["output_ids"][0] = 248046
            elif fault == "fixed":
                row["params"]["ignore_eos"] = True
            elif fault == "incomplete":
                row["meta"]["completion_tokens"] -= 1
            else:
                del row["meta"]["spec_accept_rate"]
            with self.assertRaises(ValueError):
                bench.check_counts(row, 8)
        self.phase("candidate", "greedy", FakeEngine(8, stop_at=1), "--max-new-tokens", "1",
                   "--natural-eos")
        _, rows = report.completed(self.root/"candidate/greedy")
        all_prefill = report.summarize(list(rows.values()))
        self.assertEqual(all_prefill["prefill_only_requests"], 15)
        self.assertIsNone(all_prefill["al"])
        self.assertIsNone(all_prefill["repeated_al"])
        job = dict(input_ids=[1], params=bench.params("greedy", 16, True), id="other", trial=1)
        more = bench.generate(FakeEngine(8, stop_at=3), job, 2, "s")
        more["audit"] = bench.check_counts(more, 8)
        combined = report.summarize([*rows.values(), more])
        self.assertEqual(combined["al"], 3)
        self.assertEqual(combined["decode_only_tokens_per_verify"], 2)
        self.assertEqual(combined["stopped_eos"], 16)
        self.assertEqual(combined["outputs"], 18)
        self.assertEqual(combined["repeated_al"]["mean"], 3)

    def test_natural_pairing_scopes_and_public_replay(self):
        items = list(bench.read_rows(self.prompts))
        items[0].update(benchmark="MGSM", suite="public-custom")
        items[1].update(benchmark="MGSM")
        items[2].update(suite="custom-short")
        self.prompts.write_text("".join(json.dumps(row)+"\n" for row in items))
        modes = ["ar", "candidate"]
        for phase in bench.PHASES:
            for mode, width, n in (("ar", 0, 8), ("candidate", 8, 4)):
                self.phase(mode, phase, FakeEngine(width, stop_at=n), "--natural-eos")
                meta, rows = report.completed(self.root/mode/phase)
                if phase == "distribution":
                    self.assertEqual(meta["stopping"], "fixed_length")
                    self.assertTrue(all(len(r["output_ids"]) == 2 for r in rows.values()))
                else:
                    self.assertEqual(meta["stopping"], "natural_eos_or_cap")
                    self.assertTrue(all(len(r["output_ids"]) == n for r in rows.values()))
                for r in bench.read_rows(self.root/mode/phase/"raw.jsonl"):
                    self.assertEqual(r["params"]["ignore_eos"],
                                     r["role"] != "measure" or phase == "distribution")
        out = self.root/"public"
        report.main(["--root", str(self.root), "--modes", *modes, "--phase", "all",
                     "--iterations", "10", "--public-out", str(out)])
        for phase in bench.PHASES:
            expected = bench.load(self.root/f"report-{phase}.json")
            self.assertEqual(expected, bench.load(out/f"report-{phase}.json"))
            self.assertEqual(expected, report.compare(out, modes, phase, "ar", "candidate", 10))
            for mode in modes:
                src, dest = self.root/mode/phase, out/mode/phase
                self.assertEqual({p.name for p in dest.iterdir()}, {"raw.jsonl","manifest.json","complete.json"})
                self.assertEqual(bench.load(dest/"complete.json")["redaction"]["source_raw_sha256"],
                                 bench.sha(src/"raw.jsonl"))
                for row in bench.read_rows(dest/"raw.jsonl"):
                    self.assertNotIn("input_ids", row)
                    self.assertEqual(row["input_tokens"], 3)
                    self.assertEqual(len(row["prompt_sha256"]), 64)
        result = bench.load(out/"report-greedy.json")
        groups = result["groups"]
        self.assertEqual(groups["cjk"]["metrics"]["ar"]["prompts"], 3)
        self.assertEqual(groups["cjk/public"]["metrics"]["ar"]["prompts"], 2)
        self.assertEqual(groups["cjk/context:le4096"]["metrics"]["ar"]["prompts"], 3)
        self.assertEqual(groups["public"]["metrics"]["ar"]["prompts"], 2)
        self.assertEqual(groups["private"]["metrics"]["candidate"]["prompts"], 3)
        self.assertEqual(groups["benchmark:MGSM"]["metrics"]["candidate"]["prompts"], 2)
        self.assertEqual(groups["zh/benchmark:MGSM"]["metrics"]["candidate"]["prompts"], 1)
        self.assertEqual(groups["suite:custom-short"]["metrics"]["ar"]["prompts"], 1)
        self.assertEqual(groups["suite:public-custom"]["metrics"]["ar"]["prompts"], 1)
        self.assertEqual(result["greedy_parity"]["candidate"]["length_differences"], 15)
        paired = groups["all"]["candidate_vs"]["ar"]
        self.assertEqual(paired["latency_speedup"]/2, paired["speedup"])
        short, long = {("a", 1): dict(output_ids=[0])}, {("a", 1): dict(output_ids=[0,1])}
        self.assertIsNone(report.parity(short, long)["mismatches"][0]["own_token"])
        self.assertIsNone(report.parity(long, short)["mismatches"][0]["baseline_token"])
        with self.assertRaisesRegex(ValueError, "empty directory"):
            report.publish(self.root, out, modes, bench.PHASES, "ar", "candidate", 10)
        folder = out/"ar/greedy"
        rows = list(bench.read_rows(folder/"raw.jsonl"))
        rows[0]["input_ids"] = [7, 37, 9]
        (folder/"raw.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
        marker = bench.load(folder/"complete.json")
        bench.atomic_json(folder/"complete.json", dict(marker, raw_sha256=bench.sha(folder/"raw.jsonl")))
        with self.assertRaisesRegex(ValueError, "invalid record"):
            report.completed(folder)

    def test_test_gate_subset_and_sampling(self):
        freeze = self.root/"freeze.json"
        lock = dict(candidate_sha256="e"*64, test_sha256=bench.sha(self.prompts))
        bench.atomic_json(freeze, lock)
        a = self.args("ar", "--split", "test", "--freeze", str(freeze), "--ids", "zh,en,code",
                      "--sample-ids", "zh")
        with self.assertRaisesRegex(ValueError, "complete v1"):
            bench.check_freeze(a)
        validation = self.args("ar", "--ids", "zh,en,code", "--sample-ids", "zh")
        self.assertIsNone(bench.check_freeze(validation))
        plan = bench.plan(validation, "sample", Tokenizer())
        self.assertEqual([r["id"] for r in plan if r["role"] == "measure"], ["zh"])
        self.assertEqual(plan[-1]["params"]["top_p"], 0.95)
        self.assertEqual(plan[-1]["params"]["top_k"], 20)
        self.assertLess(report.permutation([0]*40, [1]*40, 999)["permutation_p"], 0.01)
        self.assertTrue(report.permutation([0]*40, [0]*40, 999)["uninformative"])

    def test_common_long_context(self):
        self.server.write_text(json.dumps(dict(model_path="teacher", context_length=32768)))
        a = self.args("ar")
        self.assertEqual(a.context_length, 32768)
        self.assertEqual(bench.configure(a, bench.check_freeze(a))[0]["context_length"], 32768)
        with self.assertRaisesRegex(ValueError, "context_length must be"):
            bench.configure(self.args("ar", "--context-length", "4096"), None)
        with patch.object(bench, "prompt_ids", return_value=[1] * (32768-16)):
            jobs = bench.plan(a, "greedy", Tokenizer())
        row = bench.generate(FakeEngine(0), jobs[-1], 2, "s")
        keys = report.group_keys({(row["id"], row["trial"]): row})
        self.assertIn(row["lang"]+"/context:16385-32768", keys)
        self.assertIn("context:long", keys)
        with patch.object(bench, "prompt_ids", return_value=[1] * (32768-15)):
            with self.assertRaisesRegex(ValueError, "does not fit"):
                bench.plan(a, "greedy", Tokenizer())

    def test_context_prewarm_is_an_independent_paired_plan(self):
        ids = [7]*32636
        fixture = self.root/"synthetic-warmup.jsonl"
        bench.atomic_json(fixture, dict(prompt="catalogue", prompt_tokens=len(ids),
                                        prompt_sha256=bench.token_hash(ids)))
        with patch.object(bench, "PREWARM_SOURCE", fixture), patch.object(
                bench, "PREWARM_SHA", bench.sha(fixture)), patch.object(
                    bench, "prompt_ids", return_value=ids) as encode:
            self.assertIsNone(bench.prewarm_plan(self.args(), None))
            self.assertIsNone(bench.prewarm_plan(self.args("ar", "--prewarm-contexts", "off"), None))
            encode.assert_not_called()
            short = bench.prewarm_plan(self.args("ar", "--prewarm-contexts"), None)[1]
            self.assertEqual(short["input_tokens"], [320, 768, 1536, 2304, 4064])
            self.server.write_text(json.dumps(dict(model_path="teacher", context_length=32768)))
            args = self.args("ar", "--prewarm-contexts", "auto")
            plan = bench.prewarm_plan(args, None)
            self.assertEqual(plan[1]["input_tokens"], list(bench.PREWARM_LENGTHS))
            self.assertEqual(bench.prewarm_plan(self.args("candidate", "--prewarm-contexts"), None), plan)
            custom = bench.prewarm_plan(self.args("ar", "--prewarm-contexts", "2052,513"), None)
            self.assertEqual(custom[1]["input_tokens"], [2052, 513])
            for invalid in ("32768", "32637", "0", "1,1", "bad"):
                with self.assertRaises(ValueError):
                    bench.prewarm_plan(self.args("ar", "--prewarm-contexts", invalid), None)
            fixture.write_text("{}")
            with self.assertRaisesRegex(ValueError, "source changed"):
                bench.prewarm_plan(args, None)
        for mode, width in (("ar", 0), ("candidate", 4)):
            folder = self.root/mode
            folder.mkdir()
            engine = FakeEngine(width)
            summary = bench.prewarm(engine, plan, width, 3, folder)
            self.assertEqual(engine.calls, 9)
            saved = bench.load(next(folder.glob("prewarm-*.json")))
            self.assertTrue(saved["completed"])
            self.assertEqual(summary, saved["plan"])
            for row in saved["requests"]:
                self.assertEqual(row["role"], "prewarm_context")
                self.assertNotIn("input_ids", row)
                self.assertEqual(row["params"], bench.params("greedy", 9))
            a = self.args(mode, "--prewarm-contexts")
            identity = dict(width=width, mode=mode, split="validation", prompts_sha256=bench.sha(a.prompts),
                            freeze=None, target="revision", hardware={}, resolved=bench.FIXED, prewarm=summary)
            bench.run_phase(a, "greedy", engine, Tokenizer(), identity)
            self.assertEqual(len(report.completed(folder/"greedy")[1]), 15)
            with self.assertRaisesRegex(ValueError, "cannot mix"):
                bench.run_phase(a, "greedy", engine, Tokenizer(), dict(identity, prewarm=custom[1]))
        result = report.compare(self.root, ["ar", "candidate"], "greedy", "ar", "candidate", 10)
        self.assertEqual(result["groups"]["all"]["metrics"]["ar"]["prompts"], 5)
        bench.atomic_json(self.root/"report-greedy.json", result)
        out = self.root/"public"
        report.publish(self.root, out, ["ar", "candidate"], ["greedy"], "ar", "candidate", 10)
        self.assertFalse(list(out.rglob("prewarm-*.json")))
        self.assertEqual(len(report.completed(out/"candidate/greedy")[1]), 15)

    def test_dmtp_witness_and_backend_gate(self):
        for alias in ("dmtp", "dmtpft"):
            with self.subTest(alias=alias):
                self.check_worker(alias)

    def check_worker(self, alias):
        a = self.args(alias)
        meta = dict(width=8, mode=a.mode, split=a.split, prompts_sha256=bench.sha(a.prompts),
                    freeze=None, target="revision", hardware={}, resolved=bench.FIXED)
        with self.assertRaisesRegex(RuntimeError, "witness"):
            bench.run_phase(a, "greedy", FakeEngine(8), Tokenizer(), meta)
        self.assertFalse((self.root/alias/"greedy/complete.json").exists())
        marker = self.root/"worker.json"
        witness = dict(worker="DMTPWorkerV2", mtp="Qwen4ExpForCausalLMMTP", block_size=8,
                       aux_width=10240, hc_width=8192, selector_top_k=16, native_prefill_and_verify=True)
        bench.atomic_json(marker, witness)
        bench.run_phase(a, "greedy", FakeEngine(8), Tokenizer(), meta, marker)
        report.completed(self.root/alias/"greedy")
        with self.assertRaisesRegex(RuntimeError, "witness"):
            bench.check_dmtp_worker(dict(witness, hc_width=2048))
        with self.assertRaisesRegex(RuntimeError, "backend"):
            bench.inspect_engine(FakeEngine(8), dict(speculative_draft_attention_backend="flashinfer"),
                                 "DFLASH")


if __name__ == "__main__":
    unittest.main()
