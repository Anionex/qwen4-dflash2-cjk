from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from common import ROOT
from bench import load
from engine_study import configure, DEFAULTS


class EngineStudyTests(unittest.TestCase):
    def setUp(self):
        self.plan = load(ROOT/"evidence/engine/variants/head-first/variant-MixEarly.json")
        folder=TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp=Path(folder.name)

    def test_clean_control_and_shortlist(self):
        self.assertEqual(configure(self.plan,"plain",self.tmp),([],DEFAULTS,DEFAULTS,False))
        plan=deepcopy(self.plan)
        _,flags,env,cover=configure(plan,"optimized",self.tmp)
        self.assertFalse(cover)
        self.assertEqual(plan,self.plan)
        key="SGLANG_Q4_HOTPATH_VOCAB"
        self.assertEqual(Path(env[key]).name,flags[key])
        self.assertTrue(Path(env[key]).is_file())

    def test_accepts_only_known_validation_preset(self):
        for k,v in [("prompts",20),("repeats",1),("split","test"),("branch","both"),
                    ("patches",["../x"]),("patches",["dynamic","dynamic"]),("synchronous",True),
                    ("flags",{"PYTHONPATH":"abc"})]:
            with self.subTest(key=k),self.assertRaises(ValueError):
                configure(dict(self.plan,**{k:v}),"optimized",self.tmp)

    def test_no_untracked_shortlist(self):
        for field in ("SGLANG_Q4_HOTPATH_VOCAB","SGLANG_Q4_HOTPATH_VOCAB_SHA256"):
            plan=deepcopy(self.plan)
            plan["flags"][field]="0000"
            with self.assertRaises(ValueError):
                configure(plan,"optimized",self.tmp)


if __name__=="__main__":
    unittest.main()
