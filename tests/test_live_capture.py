"""Synthetic committed-prefix tests. No teacher, CUDA, SGLang or real prompts."""
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import live_capture as lc
from data_audit import audit
from train_data import index_records, cpu_batch


RID = "a"*32
EOS = 248046
ROW = dict(id="syn", lang="zh", scenario="story", prompt="写个短故事。", prompt_ids=[11, 12, 13])
TOK = Obj(decode=lambda ids: "".join(chr(0x4e00 + i % 1024) for i in ids),
          apply_chat_template=lambda *args, **kw: ROW["prompt_ids"], vocab_size=248320)


def settings(cap):
    return dict(schema=lc.SCHEMA, split="validation", teacher=lc.LOCK["teacher"]["revision"],
                tap_ids=list(lc.TAPS), draft=dict(weights_sha256=lc.bench.locked_draft("incoai")[1],
                                                config_sha256="fake"),
                sampling=dict(lc.bench.params("greedy", cap, natural=True), skip_special_tokens=False),
                plan=[[ROW["id"], lc.token_hash(ROW["prompt_ids"])]])


def simulate(folder, first, blocks, cap=64, *, tamper=None):
    """Run the real wrappers, including the nested auxiliary cache write."""
    recipe = lc.pin(folder, settings(cap))
    inputs = ROW["prompt_ids"]
    runner = Obj(spec_aux_config=Obj(dflash_target_layer_ids=list(lc.TAPS)),
                 model=Obj(model=Obj(layers_to_capture=list(lc.LAYERS))))
    w = Obj(target_worker=Obj(model_runner=runner), block_size=8, selector=Obj(),
            draft_model=Obj(shift_label=False), _append_target_hidden_to_draft_kv_by_loc=lambda **kw: None)
    w._append_target_hidden_decode = lambda **kw: w._append_target_hidden_to_draft_kv_by_loc(**kw)
    produced = [first]
    start = 0
    hist = [0]*8

    def forward(batch):
        nonlocal start
        extend = batch.forward_mode.is_extend()
        size = len(inputs) if extend else 8
        pos = torch.arange(start, start+size)
        hidden = pos[:, None].expand(-1, 10240).to(torch.bfloat16).contiguous()
        kwargs = dict(positions=pos, target_hidden=hidden)
        if extend:
            n, bonus, written = size, first, [first]
            w._append_target_hidden_to_draft_kv_by_loc(**kwargs, extend_lens=torch.tensor([n]))
        else:
            path, n, bonus = batch.block
            w._draft_block_tokens_buf = torch.tensor([path])
            hist[n-1] += 1
            written = path[1:n] + [bonus]
            produced.extend(written)
            w._append_target_hidden_decode(**kwargs, commit_lens=torch.tensor([n]))
            if tamper == "worker":
                written[-1] += 1
        # Reused buffers get clobbered after the append.
        hidden.fill_(77)
        pos.fill_(888)
        start += n
        return Obj(new_seq_lens=torch.tensor([start]), accept_lens=torch.tensor([n]),
                   next_token_ids=torch.tensor(written), next_draft_input=Obj(bonus_tokens=torch.tensor([bonus])))

    w.forward_batch_generation = forward
    lc.install(w, folder / ".incoming", cap, recipe["sha256"])

    def request(block=None):
        mode = Obj(is_idle=lambda: False, is_extend=lambda: block is None)
        w.forward_batch_generation(Obj(reqs=[Obj(rid=RID)], forward_mode=mode, prefix_lens=[0],
                                       extend_lens=[len(inputs)], is_extend_in_batch=False,
                                       input_ids=torch.tensor(inputs), block=block))

    request()
    for block in blocks:
        request(block)
    checks = len(blocks)
    n = lc.visible_length(produced, cap)
    assert n
    out = produced[:n]
    finish = dict(type="stop", matched=out[-1]) if out[-1] in lc.bench.EOS else dict(type="length", length=cap)
    meta = dict(id=RID, finish_reason=finish, prompt_tokens=len(inputs), completion_tokens=n)
    if checks:
        good = sum(i*x for i, x in enumerate(hist))
        meta.update(spec_verify_ct=checks, spec_num_correct_drafts=good, spec_num_proposed_drafts=checks*7,
                    spec_accept_length=n/checks, spec_accept_rate=good/(checks*7),
                    spec_correct_drafts_histogram=hist.copy())
    # One speculative launch that the scheduler does not expose to this request.
    request(([199]*8, 1, 103))
    if tamper == "reply":
        out[0] += 1
    reply = dict(output_ids=out, meta_info=meta, text=TOK.decode(out))
    rec = lc.ingest(folder, 0, recipe, ROW, reply, RID, TOK)
    return rec, lc.export(folder, recipe, [rec])


class LiveTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_rejection_partial_and_unfed_terminal_bonus(self):
        blocks = [([21, 55, 56, 57, 58, 59, 60, 61], 1, 22),
                  ([22, 23, 24, 25, 26, 27, 28, 29], 3, EOS)]
        rec, report = simulate(self.root, 21, blocks)
        self.assertEqual(report, lc.verify(self.root))
        self.assertEqual(rec["qa"]["unfed_tail"], [EOS])
        self.assertEqual(rec["qa"]["chunks"], [1, 3])
        self.assertEqual(rec["response"]["output_ids"], [21, 22, 23, 24, EOS])
        self.assertEqual(lc.aligned_record(rec)["output_ids"], [21, 22, 23, 24])
        data = load_file(self.root / rec["feature"]["index"]["path"])
        self.assertEqual(data["input_ids"].tolist(), [11, 12, 13, 21, 22, 23, 24])
        self.assertEqual(data["loss_mask"].tolist(), [0]*3 + [1]*4)
        self.assertEqual(data["positions"].tolist(), list(range(7)))
        self.assertEqual(data["hidden_states"][:, 0].tolist(), list(range(7)))
        config = Obj(max_position_embeddings=32768, vocab_size=248320, spec_config=Obj(
            target_features=Obj(hidden_size=2048, target_layer_ids=lc.TAPS)))
        loaded = index_records(self.root / "features.jsonl", config)
        self.assertEqual(loaded[0].supervised, 4)
        self.assertTrue(torch.equal(cpu_batch(loaded)["hidden_states"][0], data["hidden_states"]))
        prompts = self.root / "prompts.jsonl"
        prompts.write_text(json.dumps(ROW) + "\n")
        for name in ("aligned", "responses"):
            rows, _ = audit([self.root / (name+".jsonl")], prompts, 2, TOK)
            self.assertEqual(rows[0]["id"], ROW["id"])

    def test_cap_inside_full_accept_and_paired_trace(self):
        rec, report = simulate(self.root, 30, [(list(range(30, 38)), 8, 38)], cap=5)
        self.assertEqual(report["discarded_after_stop"], 3)
        self.assertEqual(rec["qa"]["counts"]["truncated_tail"], 4)
        self.assertEqual(rec["qa"]["unfed_tail"], [])
        self.assertEqual(rec["feature"]["index"]["chunks"], [3, 5])
        ident = [(ROW["id"], rec["qa"]["input_sha256"], 5, "zh", "story")]
        index = self.root / "features.jsonl"
        row = dict(id=ROW["id"], lang="zh", scenario="story", tokens=5, prompt_tokens=3,
                   masks=bytes([15, 0, 15] + [0]*9).hex())
        doc = dict(draft=settings(5)["draft"], shared=dict(index_sha256=lc.bench.sha(index),
                    validation_sha256=lc.digest(ident)), rows=[row], rows_sha256=lc.digest([row]))
        trace = self.root / "incoai.trace.json"
        lc.atomic_json(trace, doc)
        args = Obj(out=self.root, trace=trace, replay_index=None, report=None)
        totals = lc.compare(args)["live_features"]["totals"]
        self.assertEqual(totals["different_match_bits"], 0)
        self.assertEqual(totals["live_verifies"], totals["offline_verifies"])
        row["masks"] = bytes(12).hex()
        doc["rows_sha256"] = lc.digest([row])
        lc.atomic_json(trace, doc)
        totals = lc.compare(args)["live_features"]["totals"]
        self.assertEqual(totals["different_match_bits"], 4)
        self.assertEqual(totals["offline_verifies"], 4)
        doc["shared"]["index_sha256"] = "wrong"
        lc.atomic_json(trace, doc)
        with self.assertRaisesRegex(ValueError, "index"):
            lc.compare(args)

    def test_eos_inside_accepted_drafts(self):
        rec, _ = simulate(self.root, 21, [([21, 22, EOS, 24, 25, 26, 27, 28], 5, 41)])
        self.assertEqual(rec["qa"]["kept"], 3)
        self.assertEqual(rec["qa"]["discarded_after_stop"], 2)
        self.assertEqual(lc.aligned_record(rec)["output_ids"], [21, 22, EOS])
        self.assertEqual(rec["qa"]["steps"][0]["accepted"], 4)

    def test_independent_replay_equal_supervision_and_same_walk_horizon(self):
        rec, _ = simulate(self.root, 30, [(list(range(30, 38)), 3, 41), ([41]*8, 1, EOS)])
        qa = rec["qa"]
        self.assertEqual((qa["counts"]["verify"], qa["kept"]), (2, 4))
        row = dict(id=ROW["id"], lang="zh", scenario="story", tokens=4, prompt_tokens=3,
                   masks=bytes([3, 3, 3, 0, 0, 0, 0, 0, 0]).hex())
        ident = [(ROW["id"], qa["input_sha256"], 4, "zh", "story")]
        live = self.root / "features.jsonl"
        replay = self.root / "replay.jsonl"
        replay.write_text(json.dumps(dict(rec["feature"]["index"], recipe="ordinary")) + "\n")
        args = Obj(out=self.root, trace=self.root / "live.trace.json", replay_index=replay,
                   replay_trace=self.root / "replay.trace.json", report=None)

        def write(index, trace, *, chunk=32):
            shared = dict(index_sha256=lc.bench.sha(index), validation_sha256=lc.digest(ident),
                          chunk=chunk, bindings_sha256="bindings", script_sha256="script",
                          draft_schema_sha256="draft", backend="sdpa", torch="cpu", device="cpu")
            lc.atomic_json(trace, dict(draft=settings(64)["draft"], shared=shared,
                                       rows=[row], rows_sha256=lc.digest([row])))

        write(live, args.trace)
        write(replay, args.replay_trace)
        comparison = lc.compare(args)
        self.assertEqual(comparison["replayed_features"]["totals"]["live_verifies"], 1)
        self.assertEqual(comparison["replayed_features"]["offline_al_proxy"], 4)
        self.assertEqual(comparison["replayed_features"], comparison["live_features"])
        write(replay, args.replay_trace, chunk=1)
        with self.assertRaisesRegex(ValueError, "configuration changed"):
            lc.compare(args)
        args.replay_index = live
        with self.assertRaisesRegex(ValueError, "independent"):
            lc.compare(args)

    def test_missing_reordered_or_invalid_commits(self):
        step = dict(offset=0, path=list(range(30, 38)), commit=3, accepted=2, bonus=50)
        for bad in (dict(step, offset=1), dict(step, accepted=1), dict(step, path=[55]*8),
                    dict(step, bonus=33), dict(step, commit=9)):
            with self.assertRaises(ValueError):
                lc.alignment(30, [bad], [30, 31, 32, 50], 4)

    def test_prefill_only_and_one_available_row_do_not_fabricate_features(self):
        for first, blocks in [(EOS, []), (29, [([29]*8, 1, EOS)])]:
            root = self.root / str(first)
            root.mkdir()
            rec, report = simulate(root, first, blocks)
            self.assertEqual(report, lc.verify(root))
            self.assertEqual(report["usable"], 0)
            self.assertEqual(rec["qa"]["unfed_tail"], [EOS])
            self.assertFalse(list((root / "taps").iterdir()))
            self.assertEqual((root / "features.jsonl").read_text(), "")

    def test_bad_ids_and_worker_emissions_rejected(self):
        for tamper in ("reply", "worker"):
            root = self.root / tamper
            root.mkdir()
            with self.assertRaises(ValueError):
                simulate(root, 30, [(list(range(30, 38)), 8, 38)], 5, tamper=tamper)
            self.assertFalse(list((root / "records").iterdir()))

    def test_resume_rechecks_recipe_receipt_and_tensor(self):
        rec, _ = simulate(self.root, 30, [(list(range(30, 38)), 8, 38)], 5)
        recipe = lc.pin(self.root, settings(5))
        self.assertEqual(lc.receipt(self.root, 0, recipe), rec)
        with self.assertRaisesRegex(ValueError, "different live recipe"):
            lc.pin(self.root, settings(6))
        path = self.root / rec["feature"]["index"]["path"]
        with path.open("r+b") as f:
            f.seek(-1, 2)
            f.write(b"\x01")
        with self.assertRaises((ValueError, RuntimeError)):
            lc.verify(self.root)

    def test_nonsealed_membership_prompt_ids_and_no_truncation(self):
        path = self.root / "examples.jsonl"
        path.write_text(json.dumps(ROW) + "\n")
        a = Obj(prompts=path, data=self.root, split="validation", ids="syn", limit=1, max_tokens=12)
        with patch.object(lc, "checked_data", return_value=[copy.deepcopy(ROW)]):
            self.assertEqual(lc.select_prompts(a, TOK, 32), [ROW])
            with self.assertRaisesRegex(ValueError, "truncation"):
                lc.select_prompts(a, TOK, 22)
            path.write_text(json.dumps(dict(ROW, prompt_ids=[11])) + "\n")
            with self.assertRaisesRegex(ValueError, "prompt IDs"):
                lc.select_prompts(a, TOK, 32)
        a.prompts = self.root / "sealed" / "data.jsonl"
        with self.assertRaisesRegex(ValueError, "held-out"):
            lc.select_prompts(a, TOK, 32)

    def test_wrong_positions_and_dtype(self):
        for positions, dtype in (([1, 2, 3], torch.bfloat16), ([0, 1, 2], torch.float32)):
            trace = lc.LiveTrace(self.root, RID, ROW["prompt_ids"], 12, "recipe")
            with self.assertRaises(ValueError):
                trace.record(dict(positions=torch.tensor(positions), target_hidden=torch.zeros(3, 10240, dtype=dtype)), 3)


if __name__ == "__main__":
    unittest.main()
