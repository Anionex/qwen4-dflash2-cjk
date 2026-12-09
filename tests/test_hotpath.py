"""CPU checks for the independent SGLang experiments. CUDA commands are in docs/hotpath.md."""
import ast
from collections import Counter
from functools import cache
import hashlib
import json
import logging
import os
from pathlib import Path
import struct
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import hotpath_probe as probe
import hotpath_qsa as qsa
import hotpath_vocab as vocab

try:
    import torch
except ImportError:
    torch = None

SOURCE = Path(os.environ.get("SGLANG_EVAL_SOURCE", ROOT / ".run/hotpath/sglang")).resolve()
TABLE = probe.PATCHES / "sglang-hotpath-vocab65536.json"
TABLE_SHA = "6087f2d0b02f0173d64bb8b1dab2f44c6b4c41b91ed4c407876cfe9c5a1a406a"


def source_file(name):
    lock = json.loads((probe.PATCHES / f"sglang-hotpath-{name}.json").read_bytes())
    return SOURCE / next(iter(lock["files"]))


def definitions(path, names, ns):
    tree = ast.parse(path.read_bytes())
    funcs = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in names]
    if len(funcs) != len(names):
        raise ValueError("missing or duplicate functions")
    exec(compile(ast.Module(funcs, type_ignores=[]), str(path), "exec"), ns)


class HotpathTest(unittest.TestCase):
    def test_published_vocab_and_distinct_patches(self):
        table = json.loads(TABLE.read_bytes())
        self.assertEqual(probe.sha(TABLE), TABLE_SHA)
        self.assertEqual(table["token_ids_sha256"], vocab.token_hash(table["token_ids"]))
        self.assertEqual(table["token_ids"], sorted(set(table["token_ids"])))
        self.assertEqual(len(table["token_ids"]), 65536)
        self.assertEqual(table["training_rows"], 1778)
        self.assertEqual(table["training_answer_tokens"], table["covered_training_tokens"])
        self.assertEqual(table["index_sha256"], vocab.INDEX_SHA)
        self.assertEqual(table["raw_sha256"], vocab.RAW_SHA)
        changed = set()
        for name in ("head", "qsa8", "hc8"):
            p = probe.PATCHES / f"sglang-hotpath-{name}.patch"
            lock = json.loads(p.with_suffix(".json").read_bytes())
            self.assertEqual(probe.sha(p), lock["patch_sha256"])
            self.assertEqual(len(lock["files"]), 1)
            changed.update(lock["files"])
        self.assertEqual(len(changed), 3)

    def test_training_only_unique_ids_and_deterministic_ties(self):
        raw = dict(id="a", lang="zh", prompt_ids=[202], output_ids=[4, 7, 4],
                   teacher_revision=vocab.LOCK["teacher"]["revision"])
        item = dict(id="a", lang="zh", assistant_tokens=3, input_sha256=vocab.token_hash([202, 4, 7, 4]))
        self.assertEqual(vocab.frequencies([item], [dict(id="unused"), raw]), {4: 2, 7: 1})
        for idx, rows in (([item]*2, [raw]), ([item], []), ([item], [raw]*2),
                          ([item], [dict(raw, output_ids=[1, 2, 3])])):
            with self.assertRaises(ValueError):
                vocab.frequencies(idx, rows)
        ranked = Counter(reversed(range(400)))
        ranked.update([399, 399])
        self.assertEqual(vocab.select(ranked, 256), [*range(253), 399, 248044, 248046])
        self.assertEqual(vocab.select(Counter({5: 1}), 256), [*range(254), 248044, 248046])
        with self.assertRaises(ValueError):
            vocab.select(ranked, 255)

    def test_width_eight_commits_and_visible_positions(self):
        self.assertEqual([b-a for a,b in zip(qsa.PREFIXES, qsa.PREFIXES[1:9])], list(range(1, 9)))
        self.assertEqual(qsa.STRIDE, 2112)
        for i, prefix in enumerate(qsa.PREFIXES):
            for row, blocks in enumerate(qsa.blocks(prefix, i+1)):
                length = prefix + row + 1
                positions = qsa.expected_positions(blocks, length)
                self.assertEqual(len(positions), min(length//4, 512)*4 + length%4)
                self.assertEqual(len(set(positions)), len(positions))
                self.assertTrue(all(0 <= p < length for p in positions))
                # Match the Triton direct-read path from this iteration's K/V.
                self.assertEqual([p-(length-1-row%8) for p in positions if p >= prefix],
                                 [p-prefix for p in positions if p >= prefix])
                self.assertTrue(all(p-prefix <= row for p in positions if p >= prefix))
                if length <= 2048:
                    self.assertEqual(positions, list(range(length)))

    @unittest.skipUnless(source_file("qsa8").exists(), "requires the pinned eval checkout")
    def test_git_apply_sources_and_hashes(self):
        for name in ("head", "hc8", "qsa8"):
            p = source_file(name)
            original = probe.sha(p)
            with probe.patched_source(name, p) as (file, lock):
                self.assertEqual(probe.sha(file), next(iter(lock["files"].values()))["after"])
                compile(file.read_bytes(), str(file), "exec")
            self.assertEqual(probe.sha(p), original)

    @unittest.skipUnless(torch and source_file("head").exists(), "requires Torch and the eval checkout")
    def test_cpu_row_lookup_and_integrity(self):
        env = dict(cache=cache, torch=torch, _Q4_VOCAB=str(TABLE), hashlib=hashlib, os=os, json=json,
                   struct=struct, Path=Path, SimpleNamespace=NS, logger=logging.getLogger("hotpath-test"))
        with probe.patched_source("head", source_file("head")) as (file, _):
            definitions(file, ["_q4_proposal_rows"], env)
        fn = env["_q4_proposal_rows"]
        w = torch.arange(vocab.VOCAB).reshape(-1, 1)
        with patch.object(torch.cuda, "is_current_stream_capturing", return_value=False), \
             patch.dict(os.environ, {"SGLANG_Q4_HOTPATH_VOCAB_SHA256": TABLE_SHA}):
            with self.assertLogs("hotpath-test", level="WARNING"):
                tokens, head = fn(w)
            self.assertTrue(torch.equal(tokens, head.weight[:, 0]))
            self.assertIs(head, fn(w)[1])
            self.assertNotEqual(head.weight.data_ptr(), w.data_ptr())
            os.environ["SGLANG_Q4_HOTPATH_VOCAB_SHA256"] = "0"*64
            with self.assertRaisesRegex(ValueError, "unpinned"):
                fn(w.clone())

    @unittest.skipUnless(torch, "requires Torch CPU")
    def test_hc_split_reduction_and_channel_layout(self):
        rng = torch.Generator().manual_seed(20261209)
        x = torch.randn(8, 8192, generator=rng).bfloat16().float()
        down = (torch.randn(256, 8192, generator=rng) * 8192**-.5).bfloat16().float()
        up = (torch.randn(8192, 256, generator=rng) * 256**-.5).bfloat16().float()
        def activate(y):
            return torch.nn.functional.silu(y*.25).bfloat16().float()
        gate = (activate(x @ down.T) @ up.T).sigmoid()
        reference = (gate*x).reshape(8, 4, 2048).mean(1)
        parts = torch.bmm(x.view(8, 32, 256).transpose(0, 1), down.view(256, 32, 256).permute(1, 2, 0))
        act = activate(parts.sum(0))
        logits = sum(act[:, i:i+64] @ up[:, i:i+64].T for i in range(0, 256, 64))
        for tile in (8, 16, 32):
            order = torch.arange(8192).view(4, -1, tile).permute(1, 0, 2).reshape(-1, tile*4)
            mixed = (logits[:, order].sigmoid()*x[:, order]).reshape(8, -1, 4, tile).mean(2)
            self.assertLess(float((mixed.reshape(8, 2048)-reference).norm()/reference.norm()), 1e-3)

    @unittest.skipUnless(torch and source_file("qsa8").exists(), "requires Torch and the eval checkout")
    def test_backend_geometry_and_strict_fallback(self):
        ns = dict(torch=torch, get_parallel=lambda: NS(tp_size=1), get_spec=lambda: NS(speculative_algorithm="DFLASH"),
                  _resolve_trtllm_sparse_decode=lambda: True, logger=logging.getLogger("hotpath-test"))
        with probe.patched_source("qsa8", source_file("qsa8")) as (file, _):
            definitions(file, ["_try_fused_kv_attention", "_prepare_fused_kv"], ns)
        kv = torch.zeros(8, 2, 256, dtype=torch.bfloat16)
        q = NS(is_cuda=True, dtype=kv.dtype, shape=(8, 16, 256), reshape=lambda *args: None)
        view = NS(key=lambda: kv, value=lambda: kv)
        pool = NS(qsa_ring_size=16, layer_router=NS(read=lambda _: view))
        seq = torch.arange(8)
        metadata = NS(sequence_lengths=seq, row_req_pool_indices=seq, indexer_metadata=NS(decode_logical_positions=seq))
        obj = NS(_qsa8="0", _qsa8_reported=set(), _fused_kv_pool_eligible=True, token_to_kv_pool=pool,
                 _kv_shard_pool=None, compress_ratio=4, _resolve_metadata=lambda _: metadata,
                 _uses_block_indices=lambda x: x.shape[1] == 512,
                 _forward_trtllm_sparse=lambda *args, **kw: kw["new_kv"][-1])
        obj._prepare_fused_kv = lambda *args: ns["_prepare_fused_kv"](obj, *args)
        batch = NS(forward_mode=NS(is_target_verify=lambda: True, is_decode=lambda: False),
                   spec_info=NS(draft_token_num=8, topk=1), out_cache_loc=seq+1, req_pool_indices=seq[:1])
        layer = NS(layer_id=3, tp_q_head_num=16, head_dim=256)
        def run(n=512):
            return ns["_try_fused_kv_attention"](obj, q, kv, kv, layer, batch, torch.zeros(8, n))
        self.assertIsNone(run())
        obj._qsa8 = "strict"
        with self.assertLogs("hotpath-test", level="WARNING"):
            self.assertEqual(run(), 8)
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            run(2051)
        batch.spec_info.topk = 2
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            run()
        obj._qsa8 = "1"
        with self.assertLogs("hotpath-test", level="WARNING"):
            self.assertIsNone(run())


if __name__ == "__main__":
    unittest.main()
