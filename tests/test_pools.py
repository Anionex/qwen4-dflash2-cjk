import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from pools import LOCK, read_rows, reuse, write


class ReuseTest(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.args = SimpleNamespace(source=Path(root.name)/"source", out=Path(root.name)/"dest",
                                    training=False)
        self.src = self.args.source/"generated"
        self.dst = self.args.out/"generated"
        fields = dict(teacher=LOCK["teacher"]["revision"])
        self.meta = dict(fields=fields, sha256=hashlib.sha256(json.dumps(fields).encode()).hexdigest())
        row = dict(id="train", lang="zh", prompt="示例")
        valid = dict(row, id="val", prompt="验证")
        tokens = dict(prompt_ids=[5], output_ids=[9, 7], teacher_revision=fields["teacher"])
        self.train = row | tokens
        self.valid = valid | tokens
        write(self.src/"raw.jsonl", [self.train, dict(self.train, id="unused")])
        write(self.src/"validation.jsonl", [self.valid])
        (self.src/"recipe.json").write_text(json.dumps(self.meta))
        write(self.args.out/"prompts/training.jsonl", [row, dict(row, id="later")])
        write(self.args.out/"prompts/validation.jsonl", [valid])

    def test_validation_only(self):
        reuse(self.args)
        self.assertEqual(list(read_rows(self.dst/"validation.jsonl")), [self.valid])
        self.assertFalse((self.dst/"raw.jsonl").exists())
        self.assertEqual(json.loads((self.dst/"recipe.json").read_bytes()), self.meta)

    def test_extension_preserves_rows(self):
        self.args.training = True
        reuse(self.args)
        self.assertEqual(list(read_rows(self.dst/"raw.jsonl")), [self.train])
        rows = [self.train, dict(self.train, id="later")]
        write(self.dst/"raw.jsonl", rows)
        reuse(self.args)
        self.assertEqual(list(read_rows(self.dst/"raw.jsonl")), rows)
        write(self.dst/"raw.jsonl", [dict(self.train, output_ids=[6, 7])])
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            reuse(self.args)

    def test_refuse_changed_teacher_or_prompt(self):
        for row in (dict(self.valid, prompt="改写"), dict(self.valid, teacher_revision="bad")):
            write(self.src/"validation.jsonl", [row])
            with self.assertRaisesRegex(ValueError, "different source row"):
                reuse(self.args)
        write(self.src/"validation.jsonl", [dict(self.valid, id="other")])
        with self.assertRaisesRegex(ValueError, "incomplete validation"):
            reuse(self.args)


if __name__ == "__main__":
    unittest.main()
