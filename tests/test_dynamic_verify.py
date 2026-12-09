"""No engine imports or GPU. Check graph dispatch, real-row accounting and greedy acceptance."""
import ast
import hashlib
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
from dynamic_audit import audit_request
from dynamic_verify import DynamicVerify, choose, path_mass, short_graph


def controller(sync="current", policy="confidence", threshold=.25, overlap=False):
    d = DynamicVerify.__new__(DynamicVerify)
    d.runner = NS()
    d.full = (object(), NS(captured_req_width=8))
    d.short = (object(), NS(captured_req_width=4))
    d.mode, d.policy, d.threshold, d.sync = "dual", policy, threshold, sync
    d.overlap = overlap
    d.probe = policy == "confidence"
    d.events = [NS(record=lambda: None, synchronize=lambda: None, query=lambda: True) for _ in range(2)]
    d.host = [torch.empty(1) for _ in range(2)]
    d.trace = io.StringIO()
    d.reset()
    return d


def batch():
    return NS(reqs=[NS(rid="a", spec_verify_ct=0, spec_num_correct_drafts=0)],
              seq_lens=torch.tensor([17]), hisparse_coordinator=None, return_logprob=False,
              sampling_info=NS(facts=NS(all_greedy=True, grammar=False, custom_logit_processor=False)))


def launch(d, b, confidence):
    d.stage(torch.tensor([confidence]))
    w = d.select(b)
    forward = NS(input_ids=torch.arange(w), positions=torch.arange(w), out_cache_loc=torch.arange(w),
                 spec_info=NS(draft_token_num=w, num_tokens_per_req=w))
    output = NS(logits_output=NS(next_token_logits=torch.empty(w, 16), hidden_states=torch.empty(w, 10)),
                can_run_cuda_graph=True)
    d.check(forward, output)
    return w, forward, output


def reports(sync="current", threshold=.25, overlap=False, waste=False):
    d, b = controller(sync=sync, threshold=threshold, overlap=overlap), batch()
    accepted = [1, 2, 0, 3]
    values = [.2, .08, .81, .26, .14]
    widths = []
    for i in range(len(accepted) + int(waste)):
        done = max(i - int(overlap), 0)
        b.reqs[0].spec_verify_ct = done
        b.reqs[0].spec_num_correct_drafts = sum(accepted[:done])
        w, _, _ = launch(d, b, values[i])
        widths.append(w)
        d.finish()
    rows = [json.loads(x) for x in d.trace.getvalue().splitlines()]
    checks = len(accepted)
    cap = widths[:checks]
    n = 1 + checks + sum(accepted) - 1
    meta = dict(id="a", spec_verify_ct=checks, completion_tokens=n,
                spec_num_correct_drafts=sum(accepted), spec_num_proposed_drafts=7*checks,
                spec_cap_lens_histogram=[cap.count(i) for i in range(max(cap)+1)],
                spec_correct_drafts_histogram=[accepted.count(i) for i in range(max(accepted)+1)],
                spec_accept_length=n/checks, spec_cap_length=sum(cap)/checks,
                spec_accept_rate=sum(accepted)/(7*checks))
    return meta, rows


class TestDynamic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_actual_walk_softmax_at_temperature_one(self):
        torch.manual_seed(9)
        ids = torch.arange(16).expand(17, 7, 16) + 13
        scores = torch.randn(17, 7, 16, 16) * 4
        index = torch.zeros(17, dtype=torch.long)
        tokens, probs = [], []
        for j in range(7):
            s = scores[torch.arange(17), j, index]
            index = s.argmax(-1)
            tokens.append(index + 13)
            probs.append(s.softmax(-1).gather(-1, index[:, None]).squeeze(-1))
        expected = torch.stack(probs, 1).cumprod(-1)[:, 3]
        mass = path_mass(ids, scores, torch.stack(tokens, 1))
        torch.testing.assert_close(mass, expected)
        for value in (.1, .25):
            self.assertEqual([choose("confidence", value, 0, None, x) for x in mass.tolist()],
                             [4 if x < value else 8 for x in expected.tolist()])
            self.assertEqual(choose("confidence", value, 0, None, value), 8)
        with self.assertRaisesRegex(ValueError, "confidence"):
            choose("confidence", .25, 0, None, float("nan"))

    def test_graph_scope_restores_width_and_exception(self):
        marker = object()
        graph = NS(captured_req_width=8)
        spec = NS(speculative_num_draft_tokens=8)
        four = NS(update_mamba_state_after_mtp_verify=object())
        runner = NS(attn_backend=marker, decode_cuda_graph_runner=graph, init_new_workspace=False,
                    _get_attention_backend=lambda init_new_workspace: four)
        context = NS(override=lambda reason, **kw: vars(spec).update(kw))

        def capture(mr, attn_backend, speculative_num_draft_tokens):
            self.assertEqual((spec.speculative_num_draft_tokens, speculative_num_draft_tokens), (4, 4))
            self.assertIs(mr.attn_backend, four)
            self.assertIs(attn_backend, four)
            if fail:
                raise RuntimeError("capture failed")
            return NS(captured_req_width=4, attn_backend=four)

        with patch.dict(sys.modules, {
            "sglang.srt.runtime_context": NS(get_spec=lambda: spec, get_context=lambda: context),
            "sglang.srt.model_executor.runner.decode_cuda_graph_runner": NS(DecodeCudaGraphRunner=capture),
        }):
            for fail in (False, True):
                if fail:
                    with self.assertRaisesRegex(RuntimeError, "capture failed"):
                        short_graph(runner)
                else:
                    self.assertIs(short_graph(runner)[0], four)
                self.assertEqual(spec.speculative_num_draft_tokens, 8)
                self.assertIs(runner.attn_backend, marker)
                self.assertIs(runner.decode_cuda_graph_runner, graph)

    def test_dispatch_and_reject_padded_teacher_or_eager_fallback(self):
        d, b = controller(), batch()
        w, f, output = launch(d, b, .125)
        self.assertEqual(w, 4)
        self.assertIs(d.runner.attn_backend, d.short[0])
        f.input_ids = torch.arange(8)
        with self.assertRaisesRegex(RuntimeError, "mismatch"):
            d.check(f, output)
        f.input_ids = torch.arange(4)
        output.can_run_cuda_graph = False
        with self.assertRaisesRegex(RuntimeError, "mismatch"):
            d.check(f, output)
        d.finish()
        self.assertIs(d.runner.attn_backend, d.full[0])
        b.sampling_info.facts.all_greedy = False
        with self.assertRaisesRegex(RuntimeError, "greedy"):
            d.select(b)
        b.sampling_info.facts.all_greedy = True
        b.reqs.append(b.reqs[0])
        with self.assertRaisesRegex(RuntimeError, "greedy"):
            d.select(b)

    def test_audit_thresholds_and_async_accounting(self):
        for t, expected in [(.1, [8, 4, 8, 8]), (.25, [4, 4, 8, 8])]:
            meta, rows = reports(threshold=t)
            self.assertEqual([r["width"] for r in rows], expected)
            audit = audit_request(meta, rows)
            self.assertEqual(audit["teacher_rows"], sum(expected))
            self.assertEqual(audit["nominal_proposals"], 28)
            self.assertEqual(audit["verified_proposals"], sum(expected) - 4)
            self.assertEqual(audit["truncated_tail"], 1)
        for waste in (False, True):
            meta, rows = reports(sync="lagged", overlap=True, waste=waste)
            self.assertEqual([r["width"] for r in rows[:4]], [8, 4, 4, 8])
            audit = audit_request(meta, rows)
            self.assertEqual(audit["extra_rows"], 8 if waste else 0)
            self.assertEqual(audit["confidence_fallbacks"], 1)
            self.assertEqual(audit["settled_rows"], 24)

    def test_lagged_falls_back_without_synchronization(self):
        d, b = controller(sync="lagged"), batch()
        def forbidden():
            raise AssertionError("lagged policy synchronized the CPU")
        for e in d.events:
            e.synchronize, e.query = forbidden, lambda: False
        for i in range(2):
            b.reqs[0].spec_verify_ct = i
            self.assertEqual(launch(d, b, .002)[0], 8)
            d.finish()
        d.reset()
        self.assertIsNone(d.mass)
        self.assertEqual(d.step, 0)

    def test_previous_and_fixed_policies(self):
        d, b = controller(policy="previous", threshold=2), batch()
        for i, total in enumerate((0, 1, 4)):
            b.reqs[0].spec_verify_ct = i
            b.reqs[0].spec_num_correct_drafts = total
            self.assertEqual(launch(d, b, .0)[0], (8, 4, 8)[i])
            d.finish()
        for p, expected in [("fixed4", [4, 4]), ("fixed8", [8, 8]), ("alternate", [8, 4])]:
            self.assertEqual([choose(p, 2, i, None) for i in range(2)], expected)

    def test_reject_inconsistent_trace(self):
        for field, changed in (("kv_rows", 8), ("graph_width", 8), ("confidence", .5),
                               ("confidence_step", 2), ("rid", "other"), ("correct_total", 3)):
            meta, rows = reports()
            rows[0][field] = changed
            with self.assertRaises(ValueError):
                audit_request(meta, rows)
        for key, new in (("spec_num_proposed_drafts", 20), ("spec_cap_lens_histogram", [0, 4]),
                         ("spec_correct_drafts_histogram", [2, 0, 0, 2])):
            meta, rows = reports()
            meta[key] = new
            with self.assertRaises(ValueError):
                audit_request(meta, rows)

    def test_manifest_and_native_acceptance(self):
        manifest = json.loads((ROOT/"patches/sglang-dynamic.json").read_text())
        prior = json.loads((ROOT/"patches/dmtp-55468.json").read_text())
        self.assertEqual(manifest["engine"], prior["engine"])
        self.assertEqual(manifest["patch_sha256"],
                         hashlib.sha256((ROOT/"patches/sglang-dynamic.patch").read_bytes()).hexdigest())
        (name, item), = manifest["files"].items()
        self.assertEqual(item["before"], prior["files"][name]["after"])
        tree = next((r for r in (ROOT/".run/dynamic-src/work", ROOT/"src/sglang-dynamic")
                     if (r/name).exists()), None)
        if tree is None:
            self.skipTest("prepare the independent patched source for native acceptance tests")
        self.assertEqual(hashlib.sha256((tree/name).read_bytes()).hexdigest(), item["after"])
        # Isolate the pinned worker and portable greedy branch from its CUDA-only imports.
        namespace = dict(torch=torch, BlockAccept=NS, SIMULATE_ACC_LEN=0,
                         SpecTpSyncSite=NS(DFLASH_ACCEPT_GREEDY=0))
        for file, method in [
            (name, "_accept_block"),
            ("python/sglang/kernels/ops/speculative/dflash.py", "compute_dflash_correct_drafts_and_bonus"),
            ("python/sglang/srt/speculative/dflash_utils.py", "block_accept_tokens"),
        ]:
            nodes = ast.walk(ast.parse((tree/file).read_text()))
            fn, = [n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == method]
            fn.decorator_list = []
            exec("from __future__ import annotations\n" + ast.unparse(fn), namespace)
        worker = NS(block_size=8, _selector_sample=None, _use_triton_accept_bonus=False,
                    _tp_sync=NS(sync=lambda *args: None))
        for width in (4, 8):
            for hits in range(width):
                proposals = torch.arange(17, 25)[None, :width]
                pred = proposals.clone() + 1
                pred[0, hits] = 42
                result = namespace["_accept_block"](
                    worker, candidates=proposals, next_token_logits=None, sampling_info=None,
                    draft_input=None, prefix_lens=torch.tensor([31]), bs=1, target_predict=pred)
                self.assertEqual(result.tokens.shape, (1, width))
                self.assertEqual(int(result.accept_lens), hits + 1)
                self.assertEqual(int(result.new_seq_lens), 32 + hits)
                self.assertEqual(result.tokens[0, :hits + 1].tolist(), [*range(18, 18 + hits), 42])


if __name__ == "__main__":
    unittest.main()
