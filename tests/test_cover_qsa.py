import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import cover_qsa as q


class CoverageTests(unittest.TestCase):
    def test_route_reset_and_terminal_launch(self):
        self.assertTrue(q.covers(1904, 128))
        self.assertFalse(q.covers(1905, 128))
        for n in (True, 0, -1, None, 1.5):
            self.assertFalse(q.covers(n, 10))
            self.assertFalse(q.covers(10, n))
        r = q.Route()
        r.begin("a", 2000, 1)
        self.assertTrue(r.advance("a"))
        self.assertTrue(r.advance("a"))
        with self.assertRaises(ValueError):
            r.advance("a")
        r.begin("b", 31000, 128)
        with self.assertRaises(ValueError):
            r.advance("a")
        self.assertFalse(r.advance("b"))

    def test_ordered_columns_and_causal_tail(self):
        # Emulate the strict fused path for every possible row length.
        from itertools import chain
        for n in range(1, 2049):
            count = min(512, n//4)
            complete = chain.from_iterable(range(i*4, (i+1)*4) for i in range(count))
            self.assertEqual([*complete, *range(4*count, n)], list(range(n)))

    def test_dual_capture_dispatch_and_restoration(self):
        class Decoder:
            def _compute_qsa_topk_indices(self, *a):
                return None
        native = Decoder._compute_qsa_topk_indices
        class Backend:
            def update_mamba_state_after_mtp_verify(self):
                pass
        backend, aux = Backend(), Backend()
        default = NS(captured_req_width=8, attn_backend=backend)
        runner = NS(attn_backend=backend, decode_cuda_graph_runner=default, init_new_workspace=False,
                    _get_attention_backend=lambda **kw: aux)
        def capture(runner, attn_backend, speculative_num_draft_tokens):
            self.assertIs(runner.attn_backend, aux)
            self.assertIs(attn_backend, aux)
            self.assertEqual(speculative_num_draft_tokens, 8)
            for i in range(10):
                d = Decoder()
                d.indexer = NS(layer_id=i*4+3, token_topk=2048, compress_ratio=4, block_topk=512)
                x = d._compute_qsa_topk_indices(NS(shape=(8, 1)), None,
                                              NS(forward_mode=NS(is_target_verify=lambda: True)))
                self.assertEqual(x, (8, 1))
            return NS(captured_req_width=8, attn_backend=aux)
        calls = []
        def forward(batch):
            calls.append(runner.attn_backend)
            return NS(can_run_cuda_graph=batch.hit)
        worker = NS(block_size=8, selector=True, device="cpu", forward_batch_generation=forward,
                    target_worker=NS(model_runner=runner))
        fake = NS(arange=lambda *a, **kw: NS(repeat=lambda m,n:(m,n)), int32="int32")
        with patch.dict(sys.modules, torch=fake), patch.dict(os.environ,
                  SGLANG_Q4_HOTPATH_QSA8="strict", SGLANG_Q4_COVER_TRACE=""):
            q.install(worker, Decoder, capture)
        self.assertIs(Decoder._compute_qsa_topk_indices, native)
        def step(key, n, prefill=False, hit=True):
            return worker.forward_batch_generation(NS(
                forward_mode=NS(is_idle=lambda:False, is_extend=lambda:prefill),
                is_extend_in_batch=False, reqs=[NS(rid=key,sampling_params=NS(max_new_tokens=128))],
                prefix_lens=[0], extend_lens=[n], input_ids=NS(numel=lambda:n),
                sampling_info=NS(facts=NS(all_greedy=True)), return_logprob=False,
                hisparse_coordinator=None, hit=hit))
        for key,n in [("s",50),("l",16000),("s2",2)]:
            step(key,n,True)
            step(key,n)
            self.assertIs(runner.attn_backend,backend)
            self.assertIs(runner.decode_cuda_graph_runner,default)
        self.assertEqual(calls,[backend,aux,backend,backend,backend,aux])
        with self.assertRaisesRegex(ValueError,"missed"):
            step("s2",2,hit=False)
        self.assertIs(runner.attn_backend,backend)
        self.assertIs(runner.decode_cuda_graph_runner,default)


if __name__ == "__main__":
    unittest.main()
