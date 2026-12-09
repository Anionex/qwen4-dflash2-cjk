"""CPU tests for the validation-only, teacher-forced fixed-stride audit."""
import json
from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/"scripts"), str(HERE)]
import bench
import branch_replay as native
import linear_replay as linear
from test_bench import FakeEngine


def worker_fixture(truth, prompt, bad_offset=0):
    class Verify:
        def __init__(self, tokens, pos):
            self.draft_token = tokens
            self.draft_token_num = 8
            self.positions = torch.arange(pos, pos+8)

        def prepare_for_verify(self, *args, **kwargs):
            return self.draft_token.clone()

    class Worker:
        block_size = 8
        _verify_planner = None

        def __init__(self):
            self.prefix = 0
            self.windows = []

        def _accept_block(self, **kw):
            return "abandoned"

        def dump_info_records(self):
            return {}

        def forward_batch_generation(self, batch):
            if batch.forward_mode.is_extend():
                self.prefix = 0
                scores = torch.zeros(1, 64)
                scores[0, 9], scores[0, 10] = 7, 6
                return NS(next_token_ids=torch.tensor([9]), next_draft_input=NS(bonus_tokens=torch.tensor([9])),
                          logits_output=NS(next_token_logits=scores))
            start = self.prefix
            ids = torch.tensor([truth[start]] + [61]*7)
            self.windows.append(Verify(ids, len(prompt)+start+bad_offset).prepare_for_verify(batch, None).tolist())
            scores = torch.zeros(8, 64)
            for j, tok in enumerate(truth[start+1:start+9]):
                scores[j, tok] = 2
                if start+1+j == 3:
                    scores[j, 30] = 4
            result = self._accept_block(bs=1, candidates=ids, next_token_logits=scores,
                                        prefix_lens=torch.tensor([len(prompt)+start]))
            self.prefix += int(result.accept_lens)
            return result

    module = NS(DFlashWorkerV2=Worker, DFlashVerifyInput=Verify, BlockAccept=NS, SIMULATE_ACC_LEN=-1)
    batch = NS(forward_mode=NS(is_idle=lambda: False, is_extend=lambda: True), reqs=[NS(rid="r")],
               input_ids=torch.tensor(prompt), prefix_lens=[0], is_extend_in_batch=False, return_logprob=False,
               sampling_info=NS(facts=NS(all_greedy=True)))
    return module, Worker(), batch


class LinearReplayTests(unittest.TestCase):
    def test_stride_and_tail_coverage(self):
        for n in range(1, 129):
            for stride in range(1, 9):
                plan = linear.schedule(dict(output_ids=list(range(n))), stride)
                self.assertEqual([i for s in plan for i in range(s["offset"]+1, s["offset"]+s["n"]+1)],
                                 list(range(1, n)))
        for stride in (0, 9):
            with self.assertRaisesRegex(ValueError, "stride"):
                linear.schedule(dict(output_ids=[1]), stride)

    def test_logits_tie_gap_and_invalid_native_argmax(self):
        logits = torch.tensor([[.5, 2., 2.], [3., 1., 1.5]])
        self.assertEqual(linear.scores([2, 1], torch.tensor([1, 0]), logits),
                         [(1, 0., 0.), (0, 2., 1.5)])
        with self.assertRaisesRegex(ValueError, "argmax"):
            linear.scores([2], torch.tensor([0]), logits)
        with self.assertRaisesRegex(ValueError, "logits"):
            linear.scores([2], torch.tensor([0]), None)

    def test_native_force_prefill_padding_state_and_tail(self):
        prompt, truth = [2, 3], [10, 11, 12, 13, 14, 15, 16]
        module, worker, batch = worker_fixture(truth, prompt)
        original = native.install
        jobs = [dict(input_ids=prompt, output_ids=t) for t in (truth, truth[:1])]
        with linear.Hooks(4).active():
            native.install(worker, module, jobs)
            self.assertEqual(worker.dump_info_records()["linear_replay"]["scores"], [])
            first = worker.forward_batch_generation(batch)
            self.assertEqual(int(first.next_token_ids), 10)
            self.assertEqual(int(first.next_draft_input.bonus_tokens), 10)
            batch.forward_mode.is_extend = lambda: False
            a, b = worker.forward_batch_generation(batch), worker.forward_batch_generation(batch)
            self.assertEqual(worker.windows, [[10, 11, 12, 13]+[0]*4, [14, 15]+[0]*6])
            self.assertEqual(a.tokens[0, :4].tolist(), truth[1:5])
            self.assertEqual(b.tokens[0, :2].tolist(), truth[5:])
            self.assertEqual((int(a.new_seq_lens), int(b.new_seq_lens)), (6, 8))
            self.assertEqual(worker._accept_block(), "abandoned")
            data = worker.dump_info_records()["linear_replay"]
            self.assertEqual((data["completed"], len(data["scores"])), (2, len(truth)))
            self.assertEqual(data["scores"][0], (9, 1., 1.))
            self.assertEqual(data["scores"][3], (30, 2., 2.))
            self.assertEqual(data["scores"][-1], (16, 0., 2.))
            batch.forward_mode.is_extend = lambda: True
            worker.forward_batch_generation(batch)
            self.assertEqual(worker.dump_info_records()["linear_replay"]["scores"], [(9, 1., 1.)])
        self.assertIs(native.install, original)

    def test_wrong_position_rejected_before_verify(self):
        prompt, truth = [2, 3], [10, 11, 12]
        module, worker, batch = worker_fixture(truth, prompt, bad_offset=1)
        with linear.Hooks(4).active():
            native.install(worker, module, [dict(input_ids=prompt, output_ids=truth)])
            worker.forward_batch_generation(batch)
            batch.forward_mode.is_extend = lambda: False
            with self.assertRaisesRegex(ValueError, "misaligned"):
                worker.forward_batch_generation(batch)

    def test_self_repeat_is_separate_and_report_has_no_sequences(self):
        row = dict(id="prompt", trial=0, input_ids=[3]*4095, output_ids=[10, 11, 12],
                   lang="zh", audit=dict(verify=2))
        ledger = dict(rows=[row], meta={"hardware": {"engine_source": {}}},
                      raw_sha256="a"*64, manifest_sha256="b"*64)
        passes = [[[(10, 0, 1), (13, 0, 0), (12, 0, .3)],
                   [(8, .1, .1), (14, .2, .1), (12, 0, .4)]]]
        r = linear.summarize(ledger, passes, 4)
        overall = r["groups"]["all"]
        self.assertEqual((overall["positions"], overall["different"], overall["positive_gap"],
                          overall["tied_disagreements"]), (6, 3, 2, 1))
        self.assertEqual((overall["self_repeat_positions"], overall["self_repeat_different"]), (3, 2))
        self.assertEqual(r["groups"]["context:4097-16384/prefill"]["different"], 1)
        self.assertEqual(r["groups"]["continuation"]["different"], 2)
        self.assertEqual(r["rows"][0]["scores"][0][1], [1, 0, 0, None])
        self.assertEqual(r["rows"][0]["scores"][1][1], [1, .2, .1, 1])
        for key in ("input_ids", "output_ids", "session"):
            self.assertNotIn(key, json.dumps(r))

    def test_multiple_ledgers_and_validation_gate(self):
        def write(root, name, split="validation", gpu="single", redacted=False):
            folder = root/name/"MixEarly/greedy"
            folder.mkdir(exist_ok=True, parents=True)
            config = dict(mode="MixEarly", split=split, requests=1, phase="greedy", width=8,
                          freeze=None, target=bench.LOCK["teacher"]["revision"], algorithm="DFLASH",
                          prompts_sha256=linear.PROMPTS, draft_sha256="a", draft_config_sha256="b",
                          server_json_sha256="c", resolved=dict(chunked_prefill_size=-1, context_length=32768),
                          stopping="natural_eos_or_cap", seed_policy="fixed",
                          hardware=dict(gpu_uuid_hash=gpu, engine_source={name:"digest"}))
            bench.atomic_json(folder/"manifest.json", config)
            params = bench.params("greedy", 128, True)
            ids = [1, 3]
            reply = FakeEngine(8, stop_at=6).generate(ids, params)
            row = dict(seq=0, role="measure", id="synthetic", trial=0, session=name, elapsed_ns=7,
                       prompt_sha256=bench.token_hash(ids), input_ids=ids, params=params,
                       meta=reply["meta_info"], output_ids=reply["output_ids"])
            row["audit"] = bench.check_counts(row, 8)
            raw = folder/"raw.jsonl"
            raw.write_text(json.dumps(row)+"\n")
            end = dict(raw_sha256=bench.sha(raw), manifest_sha256=bench.sha(folder/"manifest.json"),
                       records=1, measured=1)
            if redacted:
                end["redaction"] = {}
            bench.atomic_json(folder/"complete.json", end)
            return f"{name}={raw}"
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            x, y = write(root, "plain"), write(root, "optimized")
            data = linear.inputs([x, y], 1)
            self.assertEqual(list(data), ["plain", "optimized"])
            with self.assertRaisesRegex(ValueError, "hardware"):
                linear.inputs([x, write(root, "changed", gpu="another")], None)
            with self.assertRaisesRegex(ValueError, "unredacted"):
                linear.inputs([write(root, "public", redacted=True)], None)
            with patch.object(linear, "completed", side_effect=AssertionError("read real data")):
                with self.assertRaisesRegex(ValueError, "validation"):
                    linear.inputs([write(root, "other", split="test")], None)

    def test_replay_checks_request_correspondence(self):
        row = dict(input_ids=[4], output_ids=[1, 2, 3])
        data = dict(rid="a", completed=1, scores=[[1, 0, 1], [2, 0, 1], [3, 0, 1]])
        engine = NS(generate=lambda **kw: dict(output_ids=[1, 2, 3], meta_info={"id":"a"}),
                    get_server_info=lambda: {"internal_states":[{"dspark_info_record":{"linear_replay":data}}]})
        self.assertEqual(linear.replay(engine, row, 4, 5), data["scores"])
        data["completed"] = 2
        with self.assertRaisesRegex(ValueError, "incomplete"):
            linear.replay(engine, row, 4, 5)

    def test_one_process_keeps_independent_sources_and_passes(self):
        class Engine:
            launches = 0
            stopped = False

            def __init__(self, **kwargs):
                Engine.launches += 1
                jobs, self.stride = self.run_scheduler_process_func.args
                self.jobs = iter(jobs)

            def generate(self, input_ids, sampling_params):
                job = next(self.jobs)
                self.assertion = (input_ids, sampling_params)
                if self.assertion != (job["input_ids"], bench.params("greedy", len(job["output_ids"]))):
                    raise AssertionError("wrong replay order")
                self.data = dict(rid="receipt", completed=len(linear.schedule(job, self.stride)),
                                 scores=[[t, 0., .25] for t in job["output_ids"]])
                return dict(output_ids=job["output_ids"], meta_info=dict(id="receipt"))

            def get_server_info(self):
                return dict(internal_states=[dict(dspark_info_record=dict(linear_replay=self.data))])

            def shutdown(self):
                Engine.stopped = True

        with tempfile.TemporaryDirectory() as tmp:
            server = Path(tmp)/"server.json"
            server.write_text("{}")
            out = Path(tmp)/"report.json"
            resolved = dict(context_length=32768)
            def ledger(name, n):
                meta = dict(hardware=dict(engine_source={name: "sha"}), mode="MixEarly", target="revision",
                            resolved=resolved, server_json_sha256=bench.sha(server),
                            draft_sha256="weights", draft_config_sha256="config")
                rows = [dict(id=name+str(i), trial=0, lang="zh", input_ids=[3+i, 2],
                             output_ids=[13+i, 14, 15, 16, 17], audit=dict(verify=2)) for i in range(n)]
                return dict(meta=meta, rows=rows, raw_sha256="raw", manifest_sha256="manifest")
            ledgers = {"plain": ledger("plain", 2), "opt": ledger("opt", 1)}
            modules = {"sglang": NS(), "sglang.srt.entrypoints.engine": NS(Engine=Engine)}
            with patch.dict(sys.modules, modules), patch.dict(linear.os.environ, clear=True), \
                    patch.object(linear, "inputs", return_value=ledgers), \
                    patch.object(linear, "check_runtime", return_value={"gpu": "fake"}), \
                    patch.object(bench, "check_target"), \
                    patch.object(bench, "configure", return_value=({"model_path":"fake"}, "DFLASH", "weights", "config")), \
                    patch.object(bench, "inspect_engine", return_value=(resolved, 8)), redirect_stdout(io.StringIO()):
                linear.main(["--server", str(server), "--raw", "plain=a", "opt=b", "--out", str(out)])
            result = bench.load(out)
            self.assertEqual((Engine.launches, Engine.stopped), (1, True))
            self.assertEqual(result["control"], "plain")
            self.assertFalse(result["timed"])
            self.assertEqual(result["ledgers"]["plain"]["groups"]["all"]["positions"], 20)
            self.assertEqual(result["ledgers"]["opt"]["groups"]["all"]["self_repeat_positions"], 5)


if __name__ == "__main__":
    unittest.main()
