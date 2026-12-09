"""CPU proof of four-way graph dispatch with the real dynamic controller and trace readers."""
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/"scripts"), str(HERE)]
import cover_dynamic as cover
from dynamic_audit import audit_request
from test_dynamic_verify import controller, batch


def mode(prefill=False):
    return NS(is_idle=lambda: False, is_extend=lambda: prefill, is_target_verify=lambda: not prefill)


def backend():
    return NS(update_mamba_state_after_mtp_verify=lambda: None)


class FourGraphTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.trace = Path(tmp.name)/"coverage.jsonl"
        self.raw = Path(tmp.name)/"raw.jsonl"
        self.calls, self.native_index = [], []
        self.failure = ""
        self.miss_width = 0
        self.d = controller(sync="lagged", threshold=.25, overlap=True)
        self.runner = self.d.runner
        self.full = self.graph(8, backend(), False)
        self.short = self.graph(4, backend(), False)
        self.d.full, self.d.short = self.full, self.short
        self.d.reset()
        self.runner.init_new_workspace = False
        self.runner._get_attention_backend = lambda **kwargs: backend()
        self.worker = NS(block_size=8, device="cpu", selector=True, _dynamic_verify=self.d,
                         target_worker=NS(model_runner=self.runner), forward_batch_generation=self.forward)
        self.spec = NS(speculative_num_draft_tokens=8)
        ctx = NS(override=lambda why, **kw: vars(self.spec).update(kw))
        self.enterContext(patch.dict(sys.modules, {
            "sglang.srt.runtime_context": NS(get_spec=lambda: self.spec, get_context=lambda: ctx),
            "sglang.srt.model_executor.runner.decode_cuda_graph_runner": NS(DecodeCudaGraphRunner=self.capture),
        }))
        self.enterContext(patch.dict(os.environ, SGLANG_Q4_HOTPATH_QSA8="strict",
                                     SGLANG_Q4_COVER_TRACE=str(self.trace)))
        test = self

        class Decoder:
            def _compute_qsa_topk_indices(self, *args):
                test.native_index.append(True)

        class QSA:
            def _uses_block_indices(self, indices):
                return indices.shape[1] == 512

            def _try_fused_kv_attention(self, q, k, v, layer, fb, indices):
                return None if len(indices) == test.miss_width else q

        self.decoder, self.qsa = Decoder, QSA
        self.native = Decoder._compute_qsa_topk_indices
        self.kernel = QSA._try_fused_kv_attention

    def graph(self, width, attention, covered):
        def execute(fb, **kw):
            self.calls.append((covered, width))
            return NS(next_token_logits=torch.ones(width, 2), hidden_states=torch.zeros(width, 7))
        graph = NS(attn_backend=attention, captured_req_width=width, can_run_graph=lambda fb: fb.hit,
                   execute=execute)
        return attention, graph

    def capture(self, runner, attn_backend, speculative_num_draft_tokens):
        w = speculative_num_draft_tokens
        self.assertEqual(self.spec.speculative_num_draft_tokens, w)
        self.assertIs(attn_backend, runner.attn_backend)
        fb = NS(forward_mode=mode(), spec_info=NS(draft_token_num=w))
        for i in range(3, 40, 4):
            layer = self.decoder()
            layer.layer_id = i
            layer.indexer = NS(layer_id=i, token_topk=2048, block_topk=512, compress_ratio=4)
            table = layer._compute_qsa_topk_indices(NS(shape=(w, 32)), None, fb)
            self.assertEqual(table.shape, (w, 512))
            self.assertTrue(torch.equal(table, torch.arange(512, dtype=torch.int32).repeat(w, 1)))
            self.qsa()._try_fused_kv_attention(object(), None, None, layer, fb, table)
        return self.graph(w, attn_backend, True)[1]

    def install(self):
        cover.install(self.worker, self.decoder, self.qsa, self.capture)
        router = self.worker.forward_batch_generation
        self.addCleanup(router.trace.close)
        self.assertIs(self.decoder._compute_qsa_topk_indices, self.native)
        self.assertIs(self.qsa._try_fused_kv_attention, self.kernel)
        self.assertEqual(self.spec.speculative_num_draft_tokens, 8)
        self.assertEqual(len({id(g) for family in (router.general, router.covered)
                              for _, g in family.values()}), 4)
        return router

    def forward(self, b):
        d, r = self.d, self.runner
        if b.forward_mode.is_extend():
            self.assertIs(r.attn_backend, self.full[0])
            self.assertIs(r.decode_cuda_graph_runner, self.full[1])
            self.decoder()._compute_qsa_topk_indices()
            d.reset()
            return NS()
        d.stage(torch.tensor([b.mass]))
        w = d.select(b)
        fb = NS(forward_mode=mode(), hit=self.failure != "eager", input_ids=torch.arange(w),
                positions=torch.arange(w), out_cache_loc=torch.arange(w),
                spec_info=NS(draft_token_num=w, num_tokens_per_req=w))
        router = self.worker.forward_batch_generation
        if self.failure == "other_family":
            family = router.general if router.active else router.covered
            r.attn_backend, r.decode_cuda_graph_runner = family[w]
        elif self.failure == "other_width":
            r.attn_backend, r.decode_cuda_graph_runner = d.short if w == 8 else d.full
        g = r.decode_cuda_graph_runner
        self.assertTrue(g.can_run_graph(fb))
        if self.failure == "wrong_launch":
            other = router.general if router.active else router.covered
            r.attn_backend, r.decode_cuda_graph_runner = other[w]
            g = r.decode_cuda_graph_runner
        logits = g.execute(fb, pp_proxy_tensors=None)
        if self.failure == "duplicate":
            g.execute(fb)
        result = NS(can_run_cuda_graph=True, speculative_num_draft_tokens=w, logits_output=logits)
        d.check(fb, result)
        d.finish()
        return result

    def begin(self, rid, n):
        b = batch()
        b.reqs[0].rid = rid
        b.reqs[0].sampling_params = NS(max_new_tokens=128)
        b.forward_mode, b.is_extend_in_batch = mode(True), False
        b.prefix_lens, b.extend_lens, b.input_ids = [0], [n], torch.arange(n)
        self.worker.forward_batch_generation(b)
        b.forward_mode, b.mass = mode(), .1
        return b

    def test_lagged_four_targets_and_existing_audits(self):
        router = self.install()
        for e in self.d.events:
            e.synchronize = lambda: self.fail("lagged control must not synchronize")
        expected = []
        raw = []
        for rid, n in (("short", 1904), ("long", 1905), ("very-long", 30000), ("new", 3)):
            b = self.begin(rid, n)
            for i, mass in enumerate((.01, .99, .01, .95, .1)):
                b.mass = mass
                done = max(0, i-1)
                b.reqs[0].spec_verify_ct = b.reqs[0].spec_num_correct_drafts = done
                self.worker.forward_batch_generation(b)
                self.assertIs(self.runner.attn_backend, self.full[0])
                self.assertIs(self.runner.decode_cuda_graph_runner, self.full[1])
                self.assertIs(self.d.full, self.full)
                self.assertIs(self.d.short, self.short)
                expected.append((n <= 1904, (8, 4, 8, 4, 8)[i]))
            meta = dict(id=rid, completion_tokens=9, finish_reason=dict(type="stop"),
                        spec_verify_ct=4, spec_num_correct_drafts=4, spec_num_proposed_drafts=28,
                        spec_correct_drafts_histogram=[0, 4], spec_cap_lens_histogram=[0]*4+[2]+[0]*3+[2],
                        spec_accept_length=9/4, spec_accept_rate=1/7, spec_cap_length=6)
            raw.append(dict(role="measure", input_tokens=n, output_ids=list(range(9)),
                            params=dict(max_new_tokens=128), elapsed_ns=9999, audit=dict(verify=4), meta=meta))
        self.assertEqual(self.calls, expected)
        self.assertEqual(len(self.native_index), 4)  # prefill always has the real indexer
        rows = [json.loads(x) for x in self.d.trace.getvalue().splitlines()]
        self.assertEqual([(r["qsa_covered"], r["qsa_graph_width"]) for r in rows], expected)
        for item in raw:
            info = audit_request(item["meta"], [r for r in rows if r["rid"] == item["meta"]["id"]])
            self.assertEqual((info["teacher_rows"], info["extra_rows"]), (32, 8))
        self.raw.write_text("".join(json.dumps(r)+"\n" for r in raw))
        routes = cover.audit(self.trace, self.raw)["routes"]
        self.assertEqual([routes[k]["requests"] for k in ("covered", "general")], [2, 2])
        self.assertIsNone(router.active)

    def test_reject_before_wrong_launch_and_restore(self):
        router = self.install()
        for n in (20, 3000):
            for fault in ("wrong_launch", "other_family", "other_width", "eager", "duplicate"):
                with self.subTest(fault=fault, n=n):
                    self.calls.clear()
                    self.failure = fault
                    b = self.begin(f"{n}-{fault}", n)
                    with self.assertRaisesRegex(ValueError, "wrong|unavailable"):
                        self.worker.forward_batch_generation(b)
                    self.assertEqual(len(self.calls), int(fault == "duplicate"))
                    self.assertIs(self.d.full, self.full)
                    self.assertIs(self.runner.attn_backend, self.full[0])
                    self.assertIs(self.runner.decode_cuda_graph_runner, self.full[1])
                    self.assertIsNone(router.active)

    def test_width_four_requires_real_fused_kernel_and_restores_on_failure(self):
        self.miss_width = 4
        with self.assertRaisesRegex(ValueError, "missing fused.*4"):
            self.install()
        self.assertEqual(self.spec.speculative_num_draft_tokens, 8)
        self.assertIs(self.decoder._compute_qsa_topk_indices, self.native)
        self.assertIs(self.qsa._try_fused_kv_attention, self.kernel)
        self.assertIs(self.runner.attn_backend, self.full[0])
        self.assertIs(self.runner.decode_cuda_graph_runner, self.full[1])

    def test_cannot_switch_route_by_changing_cap_or_request(self):
        self.install()
        b = self.begin("a", 20)
        b.reqs[0].sampling_params.max_new_tokens += 1
        with self.assertRaisesRegex(ValueError, "limit changed"):
            self.worker.forward_batch_generation(b)
        b.reqs[0].sampling_params.max_new_tokens -= 1
        b.reqs[0].rid = "b"
        with self.assertRaisesRegex(ValueError, "request mismatch"):
            self.worker.forward_batch_generation(b)
        self.assertEqual(self.calls, [])


if __name__ == "__main__":
    unittest.main()
