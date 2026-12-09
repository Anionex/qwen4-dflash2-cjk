import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest


HERE = Path(__file__).resolve().parents[1] / "research/capacity_design"
sys.path.insert(0, str(HERE))
try:
    import retrain_tiled as recipe
finally:
    sys.path.remove(str(HERE))


class TestTiledRecipe(unittest.TestCase):
    def test_rebuild_published_placement(self):
        import tiled_recipe as original
        files = original.archive()
        protocol = json.loads(files["protocol.json"])
        payload = (original.DATA / "tiled-sources.jsonl").read_bytes()
        self.assertEqual(original.sha(payload), original.INVENTORY)
        plan = original.rebuild(list(map(json.loads, payload.splitlines())), protocol)
        self.assertEqual(plan, json.loads(files["schedule.json"]))
        self.assertEqual(sum(v["slots"] for step in plan for v in step), 6372734)

    def test_changed_answer_uses_eligible_prefix_only(self):
        def row(key, lang, length):
            return SimpleNamespace(id=key, lang=lang, length=length, supervised=28)
        records = {r.id: r for r in (row("b", "zh", 73), row("c", "zh", 111),
                                      row("a", "ja", 80), row("d", "zh", 9000))}
        template = [[dict(id=k, lang="zh", bucket=recipe.bucket(80)) for k in ("absent", "b")]]
        spec = dict(width=24, seed=719, batch=2, checkpoints=[1])
        plan, counts, replaced = recipe.windows_for(records, template, spec)
        self.assertEqual((replaced, counts["1"]["total"]), (1, 48))
        self.assertEqual([x["id"] for x in plan[0]], ["c", "b"])
        for x in plan[0]:
            self.assertGreaterEqual(min(x["anchors"]), records[x["id"]].length - 28)
            self.assertLess(max(x["anchors"]), records[x["id"]].length - 1)
        # Neither a different language nor a longer context can fill the hole.
        del records["c"]
        with self.assertRaises(ValueError):
            recipe.windows_for(records, template, spec)
