"""Synthetic worker tests. The release also needs a real GPU canary."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from common import TAPS, token_hash
from teacher import batches, replay, check_file, pin_recipe
from feature_check import compare
from tap_writer import store_batch, _parts


def row(start):
    return {"id":str(start), "lang":"zh", "scenario":"test",
            "prompt_ids":list(range(start,start+4)), "output_ids":[1,2,3]}


class FakeEngine:
    def __init__(self, root, chunk, fault=None):
        self.root, self.chunk, self.fault = root, chunk, fault

    def generate(self, input_ids, **kwargs):
        outputs = []
        for ids in input_ids:
            states = [torch.arange(len(ids),dtype=torch.bfloat16)[:, None].repeat(1,2048)+i+1
                      for i in range(len(TAPS))]
            if self.fault == "nan":
                states[0][1,1] = float("nan")
            for offset in range(0,len(ids),self.chunk):
                end = min(offset+self.chunk,len(ids))
                batch = SimpleNamespace(forward_mode=SimpleNamespace(is_extend=lambda:True),
                                        extend_seq_lens_cpu=[end-offset], extend_prefix_lens_cpu=[offset])
                if self.fault=="gap" and offset==0:
                    continue
                positions = torch.arange(offset,end) + int(self.fault=="position")
                tokens = torch.tensor(ids[offset:end]) + int(self.fault=="id")
                store_batch(self.root,[i+1 for i in TAPS],tokens,positions,batch,[t[offset:end] for t in states])
            outputs.append({"output_ids":[1], "meta_info":{"prompt_tokens":len(ids),
                "completion_tokens":1,"finish_reason":{"type":"length"},
                "hidden_states":[torch.cat(states,dim=1).tolist()]}})
        return outputs


class TestCapture(unittest.TestCase):
    def test_generation_budget(self):
        rows = [{"prompt_ids": range(n)} for n in (26000, 25000, 5800, 24000, 26000)]
        groups = list(batches(rows, 32, max_tokens=57344, reserve=384))
        self.assertEqual([len(g) for g in groups], [2, 3])
        self.assertTrue(all(sum(len(r["prompt_ids"]) + 384 for r in g) <= 57344 for g in groups))
        self.assertEqual([len(g) for g in batches(rows, 32, max_tokens=16384)], [1]*5)

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.addCleanup(_parts.clear)

    def engine(self, chunk, fault=None):
        root = Path(self.dir.name)/str(chunk)/"taps"
        root.mkdir(parents=True,exist_ok=True)
        pin_recipe(root.parent,{"chunked_prefill_size":chunk})
        return FakeEngine(root,chunk if chunk>0 else 128,fault)

    def test_complete_vs_chunks(self):
        for chunk in (-1,3):
            engine = self.engine(chunk)
            item = row(11)
            actual, _ = replay(engine,[item],engine.root,compare_api=True)
            self.assertEqual(tuple(actual.shape),(7,10240))
            meta = check_file(engine.root,item)
            (engine.root.parent/"features.jsonl").write_text(json.dumps(meta)+"\n")
        result = compare(Path(self.dir.name)/"-1",Path(self.dir.name)/"3")
        self.assertTrue(result["bitwise_equal"])
        self.assertEqual(result["chunks"],[3,3,1])
        self.assertEqual(result["input_sha256"], token_hash(item["prompt_ids"]+item["output_ids"]))
        self.assertFalse(_parts)

    def test_provenance(self):
        engine = self.engine(-1)
        replay(engine,[row(18),row(30)],engine.root)
        with self.assertRaises(ValueError):
            pin_recipe(engine.root.parent,{"chunked_prefill_size":4})
        item = row(18)
        item["output_ids"].insert(0,item["prompt_ids"].pop())
        with self.assertRaises(RuntimeError):
            check_file(engine.root,item)

    def test_never_save_partial(self):
        for fault in ("gap", "position", "id", "nan"):
            with self.subTest(fault=fault):
                engine = self.engine(3,fault)
                with self.assertRaises((RuntimeError,ValueError)):
                    replay(engine,[row(5)],engine.root)
                self.assertFalse(list(engine.root.glob("*.safetensors")))
                self.assertFalse((engine.root/"active.json").exists())
                _parts.clear()

    def test_bad_multi_chunk(self):
        engine = self.engine(3)
        with self.assertRaises(RuntimeError):
            replay(engine,[row(2),row(4)],engine.root)


if __name__=="__main__":
    unittest.main()
