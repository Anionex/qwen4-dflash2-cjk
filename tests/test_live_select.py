"""A tiny live bank with real receipts, tap digests and no validation tensors."""
from contextlib import redirect_stderr
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import live_capture as live
import live_select as ls
import supervision
import teacher
import train
import train_prefix
import train_schedule
from common import LOCK, TAPS, atomic_json, read_rows, token_hash
from convert import draft_config
from train_data import LANGS, assert_disjoint, cpu_batch, holdout_records, index_records
from train_groups import BUCKETS, bucket

EOS = 248046
TEXT = dict(zh="这是可以用于检查的中文句子", ja="これは日本語で書いた文章です", ko="한국어 문장을 확인합니다",
            en="This is a sentence that we can check in English", code="def apply(x):\n    return (x + 1)")


def ingest(bank, recipe, src, i, answer, tok):
    """Feed two complete accept blocks and an unfed EOS, or just a first EOS."""
    rid = f"{i:032x}"
    prompt = src["prompt_ids"]
    emitted = answer + [EOS]
    steps = [dict(path=answer[j:j+8], accepted=7, commit=8, offset=j, bonus=emitted[j+8])
             for j in range(0, len(answer), 8)]
    key = token_hash(prompt + answer)
    stage = bank/".incoming"/rid
    atomic_json(stage.with_suffix(".json"), dict(rid=rid, recipe=recipe["sha256"], first=emitted[0],
                prompt_sha256=token_hash(prompt), input_sha256=key, steps=steps))
    meta = dict(id=rid, prompt_tokens=len(prompt), completion_tokens=len(emitted),
                finish_reason=dict(type="stop", matched=EOS))
    if steps:
        meta.update(spec_verify_ct=2, spec_num_correct_drafts=14, spec_num_proposed_drafts=14,
                    spec_accept_length=8.5, spec_accept_rate=1., spec_correct_drafts_histogram=[0]*7 + [2])
        positions = torch.arange(len(prompt) + len(answer))
        save_file(dict(input_ids=torch.tensor(prompt + answer), positions=positions,
                       loss_mask=(positions >= len(prompt)).long(),
                       hidden_states=torch.full((len(positions), 10240), i, dtype=torch.bfloat16)),
                  stage.with_suffix(".safetensors"), metadata=dict(prompt_length=str(len(prompt)),
                  positions="0..length-1", recipe=recipe["sha256"], teacher=LOCK["teacher"]["revision"],
                  input_sha256=key, tap_ids=json.dumps(TAPS), layer_inputs=json.dumps(live.LAYERS),
                  chunks=json.dumps([len(prompt), 8, 8])))
    reply = dict(output_ids=emitted, text=tok.decode(emitted), meta_info=meta)
    return live.ingest(bank, i, recipe, src, reply, rid, tok)


class TestLiveSelect(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = root = Path(temp.name).resolve()
        bank = root/"bank"
        bank.mkdir()
        cfg = root/"config.json"
        cfg.write_text("{}")
        rows, answers, decode = [], [], {}
        for i in range(18):
            key = f"prompt-{i}"
            lang = LANGS[i % 5] if i < 15 else "zh"
            ids = [i+1] * (4 + (i//5 % 3)*8)
            rows.append(dict(id=key, prompt=key, lang=lang, scenario="synthetic", prompt_ids=ids,
                             prompt_tokens=len(ids), prompt_sha256=token_hash(ids)))
            start = 1000 + i * 20
            answers.append(list(range(start, start + 16)) if i != 17 else [])
            decode[start] = (TEXT[lang if i != 15 else "en"] + " " + str(i if i != 16 else 0))
        cls.rows = rows
        tok = SimpleNamespace(vocab_size=248320,
                              decode=lambda ids: decode.get(ids[0], "") if ids else "",
                              apply_chat_template=lambda convo, **kw:
                              rows[int(convo[0]["content"].split("-")[1])]["prompt_ids"])
        # Keep the real BF16 width and file checks. Compress only the context
        # cut points to avoid allocating 2 GB of synthetic long-context data.
        tier = lambda n: 0 if n <= 20 else 1 if n <= 28 else 2
        short_bucket = lambda n: BUCKETS[tier(n)]
        overrides = [patch.object(live, "checked_data", return_value=rows),
                     patch.object(ls, "tokenizer", return_value=tok),
                     patch.object(teacher, "BINDING_SHAPE", (4, 2)),
                     patch.dict(LOCK["incoai"]["files"], {"config.json": dict(bytes=2, sha256=ls.bench.sha(cfg))}),
                     patch.object(ls.audit, "bucket_of", side_effect=lambda row: ls.audit.BUCKETS[
                         tier(len(row["prompt_ids"]) + len(row["output_ids"]))])]
        for module in (train_schedule, train_prefix, supervision):
            overrides.append(patch.object(module, "bucket", short_bucket))
        for item in overrides:
            item.start()
            cls.addClassCleanup(item.stop)
        cls.hash = ls.bench.sha(cfg)
        prompts = root/"prompts.jsonl"
        ls.audit.write_jsonl(prompts, rows)
        cls.val = dict(id="unrelated", input_sha256="a"*64, path="/does/not/exist", lang="zh",
                       scenario="fixture", tokens=30, assistant_tokens=16, prompt_tokens=14)
        ls.audit.write_jsonl(root/"val.jsonl", [cls.val])
        engine = dict(ls.bench.FIXED, context_length=32768, speculative_algorithm="DFLASH",
                      speculative_dflash_block_size=8, chunked_prefill_size=-1, dtype="bfloat16", kv_cache_dtype="bf16")
        fields = dict(schema=live.SCHEMA, split="train", teacher=LOCK["teacher"]["revision"], tap_ids=list(TAPS),
                      engine=engine, draft_revision=LOCK["incoai"]["revision"], prompts_sha256=ls.bench.sha(prompts),
                      draft=dict(weights_sha256=ls.bench.locked_draft("incoai")[1], config_sha256=cls.hash),
                      sampling=dict(ls.bench.params("greedy", 192, natural=True), skip_special_tokens=False),
                      plan=[[r["id"], r["prompt_sha256"]] for r in rows])
        recipe = live.pin(bank, fields)
        records = [ingest(bank, recipe, row, i, answer, tok)
                   for i, (row, answer) in enumerate(zip(rows, answers, strict=True))]
        live.export(bank, recipe, records)
        names = ["model.language_model.embed_tokens.weight", "lm_head.weight"]
        save_file({k: torch.full((4, 2), i, dtype=torch.bfloat16) for i, k in enumerate(names)}, root/"tables")
        atomic_json(root/"model.safetensors.index.json", dict(weight_map={k: "tables" for k in names}))
        teacher.extract_bindings(root, root/"bindings")

    def args(self, name, *extra):
        p = self.root
        return ls.args_for(["--bank", str(p/"bank"), "--teacher", str(p), "--draft", str(p),
                            "--bindings", str(p/"bindings"), "--prompts", str(p/"prompts.jsonl"),
                            "--val", str(p/"val.jsonl"), "--out", str(p/name), "--anchor-budget", "97",
                            "--anchors", "3", "--batch", "2", "--anchor-prefix", "8", *extra])

    def test_quota_alignment_and_relative_paths(self):
        a = self.args("nested/indices")
        result = ls.build(a)
        selection = result["selection"]
        self.assertEqual((selection["selected"], selection["tokens"]), (15, 240))
        self.assertEqual(selection["common_budget"], 240)
        self.assertEqual(selection["prompt_tokens"], 180)
        self.assertEqual(result["capture"]["output_tokens"], 290)
        self.assertEqual(result["capture"]["unfed_tail_tokens"], 18)
        self.assertEqual(selection["rejected_reasons"]["response_language"], 1)
        self.assertEqual(selection["rejected_reasons"]["duplicate_text"], 1)
        self.assertEqual(selection["rejected_reasons"]["insufficient_adjacent_labels"], 1)
        self.assertFalse((a.out/"val.jsonl").exists())
        self.assertEqual(set(selection["cells"]), {b + "/" + lang for b in ls.audit.BUCKETS for lang in LANGS})
        rows = index_records(a.out/"C.jsonl", draft_config())
        self.assertEqual(len(rows), 15)
        for rec, entry in zip(rows, read_rows(a.out/"C.jsonl"), strict=True):
            self.assertFalse(Path(entry["path"]).is_absolute())
            self.assertEqual(ls.bench.sha(rec.path), entry["feature_sha256"])
            self.assertEqual(rec.ids_hash, entry["input_sha256"])
            batch = cpu_batch([rec])
            self.assertEqual(int(batch["loss_mask"].sum()), 16)
            self.assertEqual(batch["input_ids"][0, :rec.length - 16].tolist(),
                             self.rows[int(rec.id.split("-")[1])]["prompt_ids"])
        self.assertEqual(result["planned"]["groups"]["all"]["anchors"], 97)
        self.assertEqual(len(list(read_rows(a.out/"audit.jsonl"))), 18)
        with self.assertRaisesRegex(ValueError, "new output"):
            ls.build(a)
        with self.assertRaisesRegex(ValueError, "minimum_tokens"):
            ls.build(self.args("too-small", "--tokens", "239"))

    def test_split_and_model_isolation(self):
        p = self.root
        first = next(read_rows(p/"bank/features.jsonl"))
        for field in ("id", "prompt_sha256", "input_sha256"):
            value = first[field] if field != "prompt_sha256" else self.rows[0][field]
            ls.audit.write_jsonl(p/"conflict", [{**self.val, field: value}])
            with self.assertRaisesRegex(ValueError, "validation"):
                ls.build(self.args("leak", "--val", str(p/"conflict")))
        with self.assertRaisesRegex(ValueError, "training recipe"):
            ls.build(self.args("bad-cap", "--max-tokens", "128"))
        path = p/"bank/recipe.json"
        original = path.read_bytes()
        for key, value in (("split", "validation"), ("teacher", "fake"), ("draft_revision", "fake")):
            doc = json.loads(original)
            doc["fields"][key] = value
            doc["sha256"] = live.signature(doc["fields"])
            try:
                atomic_json(path, doc)
                with self.assertRaisesRegex(ValueError, "training recipe"):
                    ls.build(self.args("bad-source"))
            finally:
                path.write_bytes(original)
        feature = p/"bank"/first["path"]
        data = feature.read_bytes()
        try:
            feature.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
            with self.assertRaisesRegex(ValueError, "changed feature"):
                ls.build(self.args("bad-feature"))
        finally:
            feature.write_bytes(data)

    def test_executed_exposure_and_tamper(self):
        self.execution("study")

    def test_all_eligible_execution_and_tamper(self):
        self.execution("full-study", "--all-eligible")

    def execution(self, name, *flags):
        a = self.args(name, *flags)
        summary = ls.build(a)
        run = self.root/(name + "-run")
        run.mkdir()
        forecast = summary["planned"]
        options = forecast["options"]
        config = draft_config()
        records = index_records(a.out/"C.jsonl", config)
        launch = train.args_for(["--train", str(a.out/"C.jsonl"), "--val", str(a.val), "--defer-validation",
                                 "--arm", "C", "--base", "base", "--init", "incoai", "--out", str(run),
                                 "--bindings", str(a.bindings), "--batch", "2", "--anchors", "3",
                                 "--anchor-budget", "97", "--anchor-prefix", "8"])
        assert_disjoint(records, holdout_records(launch.val))
        plan = train_schedule.schedule(records, launch, config)
        hashes = {k: v for k, v in summary["sha256"].items() if k != "audit"}
        identity = dict(sha256=hashes, options=dict(options, defer_validation=True),
                        schedule_sha256=train_schedule.digest(plan))
        atomic_json(run/"run.json", identity)
        atomic_json(run/"schedule.json", plan)
        atomic_json(run/"audit.json", dict(step=len(plan), groups=train_schedule.summarize(plan),
                                           schedule_sha256=identity["schedule_sha256"]))
        events = [dict(event="train", step=i, examples=[x["id"] for x in update], cuda_event_seconds=.1,
                       anchors=sum(len(x["anchors"]) for x in update),
                       assistant_tokens=sum(x["supervised_tokens"] for x in update),
                       prediction_slots=sum(x["prediction_slots"] for x in update))
                  for i, update in enumerate(plan, 1)]
        ls.audit.write_jsonl(run/"progress.jsonl", events)
        check = ls.args_for(["check", "--out", str(a.out), "--run", str(run), "--hash-features"])
        result = ls.check(check)
        self.assertFalse(result["validation_tensors_read"])
        self.assertEqual(result["groups"]["all"]["anchors"], 97)
        self.assertLessEqual(result["groups"]["all"]["unique_anchors"], 97)
        if a.all_eligible:
            self.assertEqual(summary["selection"]["selected"], 15)
            self.assertEqual(summary["selection"]["tokens"], 240)
            self.assertEqual(summary["selection"]["eligible_tokens"], 240)
            self.assertEqual(summary["selection"]["rejected_reasons"]["duplicate_text"], 1)
            self.assertEqual(result["usage"]["with_reuse"], forecast["usage"]["with_reuse"])
            self.assertEqual(result["usage"]["with_reuse"]["tokens"], sum(e["assistant_tokens"] for e in events))
            self.assertEqual(result["usage"]["cells"], forecast["usage"]["cells"])
            self.assertEqual(len(result["usage"]["cells"]), 15)
            self.assertEqual(result["usage"]["totals"]["unused_samples"] +
                             result["usage"]["totals"]["unique_samples"], 15)
            self.assertEqual(result["usage"]["totals"]["unused_response_tokens"] +
                             result["usage"]["distinct_visited"]["tokens"], 240)
            self.assertNotEqual(summary["selection"]["pool"]["language_share"],
                                result["usage"]["with_reuse"]["language_share"])
            ledger = a.out/"audit.jsonl"
            previous = ledger.read_bytes()
            try:
                ledger.write_bytes(previous + b"\n")
                with self.assertRaisesRegex(ValueError, "changed selection audit"):
                    ls.check(check)
            finally:
                ledger.write_bytes(previous)
        else:
            self.assertNotIn("policy", summary["selection"])
            self.assertNotIn("usage", forecast)
            self.assertNotIn("usage", result)
        check.step = 2
        partial = ls.check(check)
        self.assertEqual(partial["groups"]["all"]["anchors"], 12)
        if a.all_eligible:
            self.assertGreater(partial["usage"]["totals"]["unused_samples"], 0)
            self.assertEqual(partial["usage"]["with_reuse"]["tokens"],
                             sum(e["assistant_tokens"] for e in events[:2]))
        events[0]["anchors"] += 1
        ls.audit.write_jsonl(run/"progress.jsonl", events)
        with self.assertRaisesRegex(ValueError, "training trace"):
            ls.check(check)
        hashes["bindings"] = "0"*64
        atomic_json(run/"run.json", identity)
        with self.assertRaisesRegex(ValueError, "fingerprints"):
            ls.check(check)

    def test_all_eligible_skew_and_missing_cells(self):
        full = self.args("full-skew", "--all-eligible")
        limited = self.args("small-skew", "--tokens", "240")
        _, _, info, _ = ls.verify_bank(full)
        rows, pools = ls.audit.audit([full.bank/"aligned.jsonl"], full.prompts, full.min_tokens)
        # Length-16 synthetic rows. Add a surplus of already-approved short Chinese
        # answers after the audit, leaving only one long English record available.
        for n in range(20):
            key = f"extra-{n}"
            info[key] = dict(info["prompt-0"], id=key)
            rows.append(dict(rows[0], id=key))
            pools["zh"].append(dict(pools["zh"][0], id=key))
        with patch.object(ls.audit, "audit", side_effect=lambda *_: copy.deepcopy((rows, pools))):
            quota, _, _ = ls.select(limited, info)
            ids, report, stats = ls.select(full, info)
            self.assertEqual(len(quota), 15)
            self.assertEqual(ids, [r["id"] for r in report if not r["rejected"]])
            self.assertEqual((len(ids), stats["tokens"]), (35, 560))
            self.assertEqual(stats["pool"]["language_tokens"]["zh"], 23*16)
            self.assertEqual(stats["cells"]["long/en"]["records"], 1)
            self.assertNotIn("realized_mix", stats)
            info["prompt-13"]["raw_response_lang"] = "unknown"
            with self.assertRaisesRegex(ValueError, "long/en"):
                ls.select(full, info)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.args("contradiction", "--all-eligible", "--tokens", "100000")

    def test_true_length_boundaries(self):
        self.assertEqual([bucket(n) for n in (4096, 4097, 16384, 16385, 32768)],
                         [BUCKETS[i] for i in (0, 1, 1, 2, 2)])

    def test_full_answer_sampling_and_ledger_only(self):
        a = self.args("whole")
        a.anchor_prefix = None
        ls.audit.write_jsonl(self.root/"ledger", [{k: self.val[k] for k in ("id", "input_sha256")}])
        a.val = self.root/"ledger"
        result = ls.build(a)
        self.assertNotIn("anchor_prefix", result["planned"]["options"])
        self.assertEqual(result["origin"]["validation_rows"], 1)
        self.assertEqual(result["planned"]["groups"]["all"]["anchors"], 97)


if __name__ == "__main__":
    unittest.main()
