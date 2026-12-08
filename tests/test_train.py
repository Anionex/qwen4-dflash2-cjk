"""Fast CPU tests using the same SpecForge DFlash2 model, objective and export code."""
import json
from dataclasses import replace
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml
from safetensors.torch import load_file, save_file
from specforge.config.draft.codec import parse_draft
from specforge.export.to_sglang import export_to_sglang
from specforge.modeling import build_draft_model

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import convert
import train
from train_data import HEAD_KEY, LANGS, assert_disjoint, cpu_batch, index_records, parse_mix, visits
from common import LOCK, token_hash
from train_groups import BUCKETS, bucket
from train_schedule import controlled_visits, schedule, summarize


def mini():
    c = yaml.safe_load((convert.ROOT/"configs/draft.yaml").read_text())
    c.update(hidden_size=32, vocab_size=96, draft_vocab_size=96, num_hidden_layers=2,
             layer_types=["sliding_attention"] * 2)
    c["spec_config"]["target_features"].update(hidden_size=32, mask_token_id=95)
    c["spec_config"].update(selector_rank=8, selector_top_k=8)
    c["attention_configs"]["sliding_attention"].update(num_attention_heads=4,
                                                       num_key_value_heads=2, head_dim=8,
                                                       sliding_window=24)
    c["mlp_configs"]["default"]["intermediate_size"] = 64
    return parse_draft(c, target_config=None)


class TestTrain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(76)
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.tmp = root = Path(tmp.name)
        cls.config = config = mini()
        for module in (train, convert):
            override = patch.object(module, "draft_config", return_value=config)
            override.start()
            cls.addClassCleanup(override.stop)
        m = build_draft_model(config, dtype=torch.bfloat16)
        with torch.no_grad():
            m.candidate_selector.successor_codebook.normal_(std=0.1)
        m.save_pretrained(root/"canonical")
        export_to_sglang(root/"canonical", root/"base")
        pinned = patch.object(train, "EXPECTED", convert.sha(root/"base"/"model.safetensors"))
        pinned.start()
        cls.addClassCleanup(pinned.stop)
        save_file({k: torch.randn(96, 32, dtype=torch.bfloat16) * 0.2
                   for k in ("lm_head", "embed_tokens")}, root/"bindings.safetensors")
        for split, n in [("train", 16), ("val", 5)]:
            with (root/f"{split}.jsonl").open("w") as out:
                for i in range(n):
                    length = 24 + i % 9
                    name = f"{split}-{i}"
                    mask = (torch.arange(length) >= (4 + i % 6)).long()
                    save_file(dict(input_ids=torch.randint(0, 95, (length,)), loss_mask=mask,
                                   hidden_states=torch.randn(length, 160, dtype=torch.bfloat16)),
                              root/f"{name}.safetensors")
                    print(json.dumps(dict(id=name, lang=LANGS[i % 5], scenario="unit",
                                          path=f"{name}.safetensors")), file=out)

    def invoke(self, name, *options):
        p = self.tmp
        args = ["--base", str(p/"base"), "--bindings", str(p/"bindings.safetensors"),
                "--out", str(p/name), "--val", str(p/"val.jsonl"), "--device", "cpu",
                "--anchors", "4", "--chunk", "8", "--lr", "0.0001"]
        if "--evaluate" not in options:
            args.extend(["--train", str(p/"train.jsonl")])
        train.run(train.args_for(args + list(options)))

    def test_end_to_end_and_resume(self):
        self.invoke("full", "--smoke")
        self.invoke("split", "--smoke", "--stop-after", "5")
        self.invoke("split", "--smoke", "--resume")
        target = "step-000010/serving/model.safetensors"
        self.assertEqual(convert.sha(self.tmp/"full"/target), convert.sha(self.tmp/"split"/target))
        self.assertNotEqual(convert.sha(self.tmp/"full"/target), train.EXPECTED)
        self.assertEqual((self.tmp/"full/reloaded.json").read_bytes(),
                         (self.tmp/"split/reloaded.json").read_bytes())
        rows = [json.loads(x) for x in (self.tmp/"full/progress.jsonl").read_text().splitlines()]
        updates = [x for x in rows if x["event"] == "train"]
        self.assertEqual(len(updates), 10)
        self.assertEqual(len({item for x in updates for item in x["examples"]}), 16)
        self.assertEqual(rows[0]["future_max_abs_diff"], 0)
        self.assertGreater(rows[0]["prefix_max_abs_diff"], 0)
        weights = load_file(self.tmp/"full"/target)
        self.assertFalse(any("lm_head" in k or "embed_tokens" in k for k in weights))
        baseline = load_file(self.tmp/"base/model.safetensors")
        for prefix in ("candidate_selector.", "layers.", "fc."):
            self.assertTrue(any(not torch.equal(v, baseline[k]) for k, v in weights.items()
                                if k.startswith(prefix)), prefix)
        with self.assertRaisesRegex(ValueError, "changed inputs"):
            self.invoke("split", "--smoke", "--resume", "--lr", "0.0002")
        self.invoke("evaluation", "--evaluate", "--init", str(self.tmp/"full/step-000010/serving"))
        self.assertEqual((self.tmp/"evaluation/validation.json").read_bytes(),
                         (self.tmp/"full/step-000010/validation.json").read_bytes())

    def test_distillation_alignment_and_export(self):
        p = self.tmp
        bindings_sha = convert.sha(p/"bindings.safetensors")
        rows = []
        for line in (p/"train.jsonl").read_text().splitlines():
            item = json.loads(line)
            tensors = load_file(p/item["path"])
            ids, mask = tensors["input_ids"], tensors["loss_mask"]
            cut = len(ids) - int(mask.sum())
            digest = token_hash(ids.tolist())
            meta = dict(teacher=LOCK["teacher"]["revision"], recipe="fixed", input_sha256=digest,
                        prompt_length=str(cut))
            path, head = p/(item["id"]+".taps"), p/(item["id"]+".head")
            save_file(tensors, path, metadata=dict(meta, positions="0..length-1",
                      tap_ids=json.dumps(list(self.config.spec_config.target_features.target_layer_ids))))
            states = torch.randn(len(ids)-cut, 32, dtype=torch.bfloat16)
            save_file({HEAD_KEY: states}, head, metadata=dict(meta, positions="P-1..L-2"))
            rows.append(dict(item, path=path.name, head_path=head.name, head_sha256=convert.sha(head),
                             recipe="fixed", input_sha256=digest, bindings_sha256=bindings_sha))
        index = p/"soft.jsonl"
        index.write_text("".join(json.dumps(r)+"\n" for r in rows))
        records = index_records(index, self.config, soft=True, bindings_sha256=bindings_sha)
        with self.assertRaisesRegex(ValueError, "changed frozen output head"):
            index_records(index, self.config, soft=True, bindings_sha256="wrong")
        batch = cpu_batch(records)
        for i, row in enumerate(records):
            readout = batch[HEAD_KEY][i]
            start, stop = row.length-row.supervised-1, row.length-1
            self.assertTrue(torch.equal(readout[start:stop], load_file(row.head_path)[HEAD_KEY]))
            self.assertEqual(int(readout[:start].count_nonzero() + readout[stop:].count_nonzero()), 0)
        self.assertNotIn(HEAD_KEY, cpu_batch(index_records(index, self.config)))
        self.invoke("soft", "--smoke", "--train", str(index), "--objective", "kl", "--checkpoint-loss")
        model = load_file(p/"soft/step-000010/serving/model.safetensors")
        self.assertFalse(any("lm_head" in k or "embed_tokens" in k for k in model))
        self.assertFalse(torch.equal(model["fc.weight"], load_file(p/"base/model.safetensors")["fc.weight"]))
        self.invoke("sharp", "--smoke", "--train", str(index), "--objective", "kl",
                    "--teacher-temperature", "0.5", "--checkpoint-loss")
        sharp = load_file(p/"sharp/step-000010/serving/model.safetensors")
        self.assertEqual(model.keys(), sharp.keys())
        self.assertTrue(any(not torch.equal(sharp[k], model[k]) for k in model))
        self.assertEqual((p/"sharp/schedule.json").read_bytes(), (p/"soft/schedule.json").read_bytes())
        self.assertEqual(json.loads((p/"sharp/run.json").read_text())["options"]["teacher_temperature"], 0.5)
        for token in ("ce", "kl"):
            name = "selector-"+token
            self.invoke(name, "--smoke", "--train", str(index), "--objective", token,
                        "--selector-objective", "kl", "--checkpoint-loss")
            other = load_file(p/name/"step-000010/serving/model.safetensors")
            self.assertEqual((p/name/"schedule.json").read_bytes(), (p/"soft/schedule.json").read_bytes())
            self.assertTrue(any(not torch.equal(other[k], model[k]) for k in model
                                if k.startswith("candidate_selector.")))
        for field, message in (("head_sha256", "checksum"), ("recipe", "inconsistent"),
                               ("input_sha256", "inconsistent")):
            index.write_text(json.dumps({**rows[0], field: "wrong"})+"\n")
            with self.assertRaisesRegex(ValueError, message):
                index_records(index, self.config, soft=True)
        with self.assertRaisesRegex(ValueError, "missing soft targets"):
            index_records(p/"train.jsonl", self.config, soft=True)

    def test_temperature_only_changes_teacher_scores(self):
        head = torch.nn.Linear(8, 16, bias=False, dtype=torch.bfloat16).requires_grad_(False)
        x = torch.randn(3, 8, dtype=torch.bfloat16)
        old = head(x).clone()
        sharp = train.TemperatureHead(head, 0.5)
        self.assertIs(sharp.weight, head.weight)
        self.assertTrue(torch.equal(sharp(x), 2 * old))
        self.assertTrue(torch.equal(head(x), old))
        args = ["--base", "base", "--bindings", "bindings", "--out", "train",
                "--train", "rows", "--teacher-temperature"]
        with patch("sys.stderr"):
            for extra in (["1"], ["0", "--objective", "kl"], ["nan", "--selector-objective", "kl"]):
                with self.assertRaises(SystemExit):
                    train.args_for(args + extra)

    def test_deferred_validation_keeps_separation_and_resume_identity(self):
        p = self.tmp
        ledger = p/"ledger.jsonl"
        records = index_records(p/"val.jsonl", self.config)
        rows = [dict(id=r.id, lang=r.lang, scenario=r.scenario, path=f"absent/{r.id}",
                     tokens=r.length, prompt_tokens=r.length-r.supervised,
                     assistant_tokens=r.supervised, input_sha256=r.ids_hash) for r in records]
        ledger.write_text("".join(json.dumps(r)+"\n" for r in rows))
        options = ["--val", str(ledger), "--arm", "A", "--anchor-budget", "32",
                   "--defer-validation", "--save-every", "1"]
        self.invoke("deferred", *options, "--stop-after", "1")
        self.invoke("deferred", *options, "--resume")
        state = json.loads((p/"deferred/run.json").read_text())
        self.assertEqual((state["val_rows"], state["deferred_validation_rows"]), (0, 5))
        self.assertEqual(state["validation_sha256"], train.digest([
            (r.id, r.ids_hash, r.supervised, r.lang, r.scenario) for r in records]))
        self.assertFalse((p/"deferred/step-000002/validation.json").exists())
        self.assertTrue((p/"deferred/step-000002/serving/model.safetensors").is_file())
        ledger.write_text(json.dumps(rows[0]))
        with self.assertRaisesRegex(ValueError, "changed inputs"):
            self.invoke("deferred", *options, "--resume")
        stream = index_records(p/"train.jsonl", self.config)[0].ids_hash
        for change in ({"id": "train-0"}, {"input_sha256": stream}, {"path": "train-0.safetensors"}):
            ledger.write_text(json.dumps(rows[0] | change))
            with self.assertRaisesRegex(ValueError, "overlap"):
                self.invoke("deferred", *options, "--resume")
        ledger.write_text(json.dumps(rows[0] | {"prompt_tokens": 0}))
        with self.assertRaisesRegex(ValueError, "invalid validation ledger"):
            train.holdout_records(ledger)

    def test_data_and_sampling(self):
        records = index_records(self.tmp/"train.jsonl", self.config)
        with self.assertRaisesRegex(ValueError, "overlap"):
            assert_disjoint(records, records[:1])
        mix = parse_mix("60,10,10,10,10")
        a = list(visits(records, 140, 12, mix))
        self.assertEqual(a, list(visits(records, 140, 12, mix)))
        n = sum(row.supervised for row in a)
        for lang in LANGS:
            self.assertAlmostEqual(sum(row.supervised for row in a if row.lang == lang)/n,
                                   mix[lang], delta=0.02)
        with self.assertRaises(ValueError):
            parse_mix("60,10,10,-1,21")
        self.invoke("uniform", "--mix", "60,10,10,10,10", "--steps", "2",
                    "--checkpoint-loss", "--weighting", "uniform")

    def test_controlled_arms_and_short_final_update(self):
        p = self.tmp
        init = p/"second-init"
        init.mkdir()
        (init/"config.json").write_bytes((p/"base/config.json").read_bytes())
        state = load_file(p/"base/model.safetensors")
        state["fc.weight"] = -state["fc.weight"]
        save_file(state, init/"model.safetensors")
        shared = ["--anchor-budget", "35", "--max-padded-tokens", "35", "--lr", "0.00001"]
        self.invoke("arm-a", "--arm", "A", *shared)
        locked = {"sha256": convert.sha(init/"model.safetensors")}
        with patch.dict(train.LOCK["incoai"]["files"], {"model.safetensors": locked}):
            self.invoke("arm-b", "--arm", "B", "--init", str(init), *shared)
        a, b = [json.loads((p/d/"run.json").read_text()) for d in ("arm-a", "arm-b")]
        self.assertEqual(a["schedule_sha256"], b["schedule_sha256"])
        self.assertEqual(a["control_sha256"], b["control_sha256"])
        self.assertNotEqual(a["sha256"]["base"], b["sha256"]["init"])
        steps = json.loads((p/"arm-b/schedule.json").read_text())
        self.assertEqual([sum(len(r["anchors"]) for r in step) for step in steps], [16, 16, 3])
        audit = json.loads((p/"arm-b/audit.json").read_text())
        self.assertEqual(audit["totals"]["anchors"], 35)
        self.assertEqual(audit["groups"]["all"]["input_tokens"], audit["totals"]["input_tokens"])
        results = json.loads((p/"arm-b/step-000003/validation.json").read_text())
        self.assertIn("zh/context:le4096", results["groups"])
        with self.assertRaisesRegex(ValueError, "pinned IncoAI"):
            self.invoke("bad-arm", "--arm", "B", "--init", str(init), *shared)

    def test_context_balance_and_alignment(self):
        rows = index_records(self.tmp/"train.jsonl", self.config)
        pools = [replace(row, id=f"{size}-{row.id}", length=size, supervised=24)
                 for size in (111, 4097, 16385) for row in rows[:5]]
        self.assertEqual([bucket(n) for n in (4096, 4097, 16384, 16385, 32768)],
                         [BUCKETS[i] for i in (0, 1, 1, 2, 2)])
        with self.assertRaisesRegex(ValueError, "missing requested"):
            next(controlled_visits(rows, "C", 42))
        source = controlled_visits(pools, "C", 42)
        visits = [next(source) for _ in range(2000)]
        focus = controlled_visits(pools, "C", 42, parse_mix("70,10,10,5,5"))
        altered = [next(focus) for _ in range(2000)]
        self.assertEqual([bucket(r.length) for r in visits], [bucket(r.length) for r in altered])
        for b, target in zip(BUCKETS, (1200, 500, 300)):
            group = [r for r in visits if bucket(r.length) == b]
            self.assertEqual(len(group), target)
            self.assertEqual([sum(r.lang == lang for r in group) for lang in LANGS],
                             [target * x // 10 for x in (6, 1, 1, 1, 1)])
            changed = [r for r in altered if bucket(r.length) == b]
            self.assertEqual([sum(r.lang == lang for r in changed) for lang in LANGS],
                             [target * x // 20 for x in (14, 2, 2, 1, 1)])
        args = train.args_for(["--arm", "C", "--anchor-budget", "83", "--batch", "2",
                               "--anchors", "26", "--base", "b", "--init", "i", "--out", "o",
                               "--train", "train", "--val", "val", "--bindings", "h"])
        plan = schedule(pools, args, self.config)
        self.assertEqual(plan, schedule(list(reversed(pools)), args, self.config))
        self.assertEqual(summarize(plan)["all"]["anchors"], 83)
        self.assertGreater(len(plan[0]), args.batch)
        for update in plan:
            for r in update:
                self.assertTrue(all(r["prompt_tokens"] <= idx < r["input_tokens"] - 1
                                    for idx in r["anchors"]))

    def test_profile_long(self):
        p = self.tmp
        length = 32768
        name = "long.safetensors"
        save_file(dict(input_ids=torch.randint(0, 95, (length,)),
                       loss_mask=(torch.arange(length) >= length - 14).long(),
                       hidden_states=torch.randn(length, 160, dtype=torch.bfloat16)), p/name)
        (p/"long.jsonl").write_text(json.dumps(dict(id="long", lang="zh", scenario="unit", path=name)))
        args = train.args_for(["--base", str(p/"base"), "--bindings", str(p/"bindings.safetensors"),
                               "--out", str(p/"profile"), "--train", str(p/"long.jsonl"),
                               "--device", "cpu", "--profile-32k", "--steps", "1",
                               "--anchors", "4", "--chunk", "4", "--checkpoint-loss"])
        train.run(args)
        profile = json.loads((p/"profile/profile.json").read_text())
        self.assertTrue(profile["updated"])
        self.assertEqual(profile["input_tokens"], length)
        self.assertFalse(list((p/"profile").glob("step-*")))
        self.assertFalse((p/"profile/last.pt").exists())


if __name__ == "__main__":
    unittest.main()
