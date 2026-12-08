"""Tiny CPU SpecForge draft, with a synthetic stand-in for SGLang's scheduler."""
from contextlib import ExitStack
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as Obj
import unittest

import torch
from safetensors.torch import load_file
from specforge.algorithms.objectives.inputs import prepare_blocks
from specforge.modeling import build_draft_model

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from test_train import mini
import block_parity as probe


def synthetic_worker(graph):
    storage = [tuple(torch.zeros(64, 2, 8, dtype=torch.bfloat16) for _ in range(2)) for _ in range(2)]
    router = Obj(layer=lambda i: Obj(owner=True, kv=lambda: storage[i]))
    result = Obj(can_run_graph=graph, logits_output=Obj())
    runner = Obj(token_to_kv_pool=Obj(layer_router=router), forward=lambda batch: result)
    layers = [Obj(self_attn=Obj(attn=Obj(layer_id=i))) for i in range(2)]
    worker = Obj(draft_model=Obj(shift_label=False, layers=layers), draft_model_runner=runner,
                 block_size=8, _fused_select=None, _draft_sampler=Obj() if graph else None,
                 _append_target_hidden_to_draft_kv_by_loc=lambda **kw: None,
                 selector=Obj(build_lattice=lambda **kw: kw["scores"]))
    # Exercise a nested eager decode write. It must not be counted as new prefill.
    worker._append_target_hidden_decode = lambda **kw: worker._append_target_hidden_to_draft_kv_by_loc(**kw)
    return worker, storage, result


class TestParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(504)
        cls.model = build_draft_model(mini(), dtype=torch.bfloat16, backend="sdpa").eval()
        with torch.no_grad():
            for name in ("embed_tokens", "lm_head"):
                getattr(cls.model, name).load_target_weight(torch.randn(96, 32, dtype=torch.bfloat16) * 0.2)
            cls.model.candidate_selector.successor_codebook.normal_(std=0.2)

    @torch.no_grad()
    def simulate(self, graph):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        root = Path(root.name)
        worker, storage, result = synthetic_worker(graph)
        trace = probe.Trace(root)
        probe.install(worker, trace)
        ids = torch.randint(1, 94, (44,))
        features = torch.randn(44, 160, dtype=torch.bfloat16)
        locs = torch.randperm(64)[:44]
        prompt = 11

        def event(start, n):
            return dict(positions=torch.arange(start, start+n),
                        target_hidden=features[start:start+n].clone(), cache_loc=locs[start:start+n])

        for s, n in ((0, 6), (6, 5)):
            worker._append_target_hidden_to_draft_kv_by_loc(**event(s, n), extend_lens=torch.tensor([n]))
        # A full rejection and a full acceptance both precede a genuine partial.
        anchor = prompt
        for committed in (1, 8, 3, 4):
            cfg = self.model.config.draft
            data = dict(input_ids=ids[:anchor+8][None], loss_mask=torch.ones(1, anchor+8),
                        anchors=torch.tensor([[anchor]]), anchor_keep=torch.tensor([[True]]))
            blocks = prepare_blocks(cfg, data)
            fake_kv = {}
            with ExitStack() as stack:
                for label, layer in zip(("first", "last"), self.model.backbone.layers):
                    probe.trace_kv(stack, layer.self_attn, label, fake_kv, anchor, anchor)
                hidden = self.model(blocks.input_ids, features[:anchor+8][None], blocks.layer_inputs,
                                    output_logits=False).hidden_states
            for i, label in enumerate(("first", "last")):
                for values, suffix in zip(storage[i], ("k", "v")):
                    values[locs[:anchor]] = fake_kv[f"{label}_{suffix}"]
            unary, candidates = self.model.compute_logits(hidden[:, 1:]).topk(8)
            kwargs = dict(candidate_ids=candidates, unary_logits=unary, hidden_states=hidden[:, 1:],
                          anchor_token_ids=ids[anchor:anchor+1])
            path = self.model.candidate_selector.greedy_path(**kwargs)[0]
            batch = Obj(batch_size=1, positions=torch.arange(anchor, anchor+8),
                        input_ids=blocks.input_ids[0], input_embeds=self.model.embed_tokens(blocks.input_ids)[0])
            result.logits_output.hidden_states = hidden[0]
            if graph:
                worker._draft_sampler.candidate_out = candidates.clone()
            worker.draft_model_runner.forward(batch)
            if graph:
                worker._draft_sampler.candidate_out.zero_()
            else:
                worker.selector.build_lattice(scores=self.model.candidate_selector.build_lattice(**kwargs), **kwargs)
            tokens = torch.cat((ids[anchor:anchor+1], path))
            ids[anchor:anchor+committed] = tokens[:committed]
            worker._draft_block_tokens_buf = tokens[None]
            kw = event(anchor, 8)
            worker._append_target_hidden_decode(**kw, commit_lens=torch.tensor([committed]))
            kw["target_hidden"].zero_()
            anchor += committed
        self.assertTrue(trace.done)
        rows = {case: load_file(root/f"{case}.safetensors") for case in probe.CASES}
        self.assertEqual(rows["after_partial"]["commits"].tolist(), [1, 8, 3])
        self.assertTrue(torch.equal(rows["after_partial"]["features"], features[:prompt+12]))
        return rows, ids, prompt

    def test_graph_and_eager_with_real_specforge_replay(self):
        for graph in (True, False):
            rows, ids, n = self.simulate(graph)
            for case, trace in rows.items():
                result = probe.replay_block(self.model, trace, ids, n, case)
                self.assertEqual(result["graph"], graph)
                self.assertEqual(result["observed_lattice"], not graph)
                self.assertEqual(result["hidden"]["changed"], 0)
                self.assertEqual(len(result["context_kv"]), 4)
                self.assertTrue(all(v["changed"] == 0 for v in result["context_kv"].values()))
                self.assertEqual(result["full_replay"]["path"]["equal_prefix"], 7)
                self.assertEqual(result["same_hidden"]["fixed_candidates_path"]["equal_prefix"], 7)
                if not graph:
                    self.assertEqual(result["same_hidden"]["lattice"]["changed"], 0)

    def test_corruption_and_prefix_guards(self):
        rows, ids, n = self.simulate(False)
        b = rows["after_partial"]
        b["last_v"][0, 0, 0] += 1
        b["lattice"][0, 0, 0] += 1
        result = probe.replay_block(self.model, b, ids, n, "after_partial")
        self.assertEqual(result["context_kv"]["last_v"]["changed"], 1)
        self.assertEqual(result["same_hidden"]["lattice"]["changed"], 1)
        for field in ("positions", "ids", "committed_ids", "target_positions", "commits"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                probe.replay_block(self.model, dict(b, **{field: b[field]+1}), ids, n, "after_partial")
        with self.assertRaisesRegex(ValueError, "candidate set"):
            probe.replay_block(self.model, dict(b, proposed=b["proposed"]+100), ids, n, "after_partial")

    def test_no_partial_or_shift(self):
        self.assertIsNone(probe.case_for([8, 1]))
        self.assertIsNone(probe.case_for([1, 8]))
        self.assertEqual(probe.case_for([7]), "after_partial")
        with self.assertRaisesRegex(ValueError, "contiguous"):
            probe.Trace(".").append({"positions": torch.arange(1, 4)}, 3)
        trace = probe.Trace(".", end=12)
        trace.length = 12
        trace.before(None, None)
        self.assertTrue(trace.done)
        self.assertIsNone(trace.pending)

    def test_equal_cutoff_with_different_sets(self):
        logits = torch.zeros(1, 7, 96)
        logits[:, :, :7] = torch.arange(1, 8, dtype=torch.float32)
        _, candidates = logits.topk(8)
        # Move one tied candidate across the boundary while keeping the other seven.
        candidates[0, 2, 7] = 9 if candidates[0, 2, 7] == 8 else 8
        model = Obj(compute_logits=lambda _: logits, candidate_selector=self.model.candidate_selector)
        b = dict(candidates=candidates[0], proposed=torch.full((7,), 6, dtype=torch.long))
        with torch.no_grad():
            stats = probe.head_comparison(model, torch.zeros(8, 32, dtype=torch.bfloat16), b,
                                          torch.tensor([3]), isolate=True)
        self.assertEqual(stats["cutoff_ties"], 7)
        self.assertEqual(stats["equal_sets"], 6)
        self.assertEqual(stats["differing_sets_on_tied_slots"], 1)
        self.assertEqual(stats["fixed_unary_source"], "specforge_reprojection")


if __name__ == "__main__":
    unittest.main()
