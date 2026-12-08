"""Offline compatibility checks on an isolated copy of the locked SGLang files.

Set SGLANG_SOURCE to a pinned checkout after patch_sglang.py and DMTP_CONFIG
to the downloaded config.json. The tests load no GPU runtime or model weights.
"""
import ast
from contextlib import contextmanager
import inspect
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
import bench
import patch_dmtp as port
from fetch import valid

SOURCE = Path(os.getenv("SGLANG_SOURCE", ROOT/".run/sglang"))
CONFIG = Path(os.getenv("DMTP_CONFIG", ROOT/".run/train/dmtp/config.json"))


def nodes(path, *names):
    tree = ast.parse(path.read_text())
    return [n for n in tree.body if getattr(n, "name", None) in names]


def load_definitions(path, names, scope):
    body = nodes(path, *names)
    if len(body) != len(names):
        raise AssertionError(f"missing definitions in {path}: {names}")
    module = ast.Module(body=body, type_ignores=[])
    import __future__
    exec(compile(module, str(path), "exec", flags=__future__.annotations.compiler_flag), scope)


def signature(path, cls, method):
    """Bind calls against source signatures without importing CUDA-only dependencies."""
    definition, = nodes(path, cls)
    function, = [f for f in definition.body if getattr(f, "name", None) == method]
    function.body = [ast.Pass()]
    function.decorator_list = []
    function.returns = None
    for arg in ast.walk(function.args):
        if isinstance(arg, ast.arg):
            arg.annotation = None
    function.args.defaults = [ast.Constant(None) for _ in function.args.defaults]
    function.args.kw_defaults = [ast.Constant(None) if k else None for k in function.args.kw_defaults]
    mod = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
    scope = {}
    exec(compile(mod, str(path), "exec"), scope)
    return inspect.signature(scope[method])


@unittest.skipUnless((SOURCE/"python/sglang/srt").is_dir(), "needs pinned SGLang source")
class TestDMTP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.stage = Path(tmp.name)
        cls.srt = cls.stage/"python/sglang/srt"
        for name, entry in port.manifest()["files"].items():
            src = SOURCE/name
            if (not os.getenv("SGLANG_SOURCE") and src.name == "qwen4_exp.py"
                    and port.sha(src) != entry["before"]):
                src = ROOT/".run/patch-check"/name
            if src.is_file():
                (cls.stage/name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, cls.stage/name)
        if (cls.srt/"speculative/dmtp_worker.py").exists():
            port.install(cls.stage, revert=True)
        port.verify(cls.stage, "before")
        port.install(cls.stage, check=True)
        port.verify(cls.stage, "before")
        port.install(cls.stage)
        port.verify(cls.stage)
        cls.dmtp = cls.srt/"speculative/dmtp_worker.py"

    def test_idempotent_and_reversible(self):
        self.assertEqual(port.install(self.stage), "already verified")
        self.assertEqual(port.install(self.stage, revert=True), "reverted")
        port.verify(self.stage, "before")
        self.assertFalse(self.dmtp.exists())
        self.assertEqual(port.install(self.stage), "installed")
        package = NS(__file__=self.srt.parent/"__init__.py")
        self.assertEqual(len(bench.engine_sources(package, require_dmtp=True)), 11)
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp)/"engine"
            shutil.copytree(self.stage, copy)
            (copy/"python/sglang/srt/models/dflash.py").write_text("drift")
            with self.assertRaisesRegex(ValueError, "unexpected"):
                port.install(copy, revert=True)
            self.assertTrue((copy/"python/sglang/srt/speculative/dmtp_worker.py").is_file())

    def test_runtime_imports_and_api_signatures(self):
        for node in ast.walk(ast.parse(self.dmtp.read_text())):
            if not isinstance(node, ast.ImportFrom) or not node.module.startswith("sglang."):
                continue
            module = Path(node.module.replace(".", "/"))
            file = next(base/"python"/rel for base in (self.stage, SOURCE)
                        for rel in (module.with_suffix(".py"), module/"__init__.py")
                        if (base/"python"/rel).is_file())
            tree = ast.parse(file.read_text())
            known = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
            known |= {n.asname or n.name for n in ast.walk(tree) if isinstance(n, ast.alias)}
            known |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
            self.assertFalse({a.name for a in node.names} - known, node.module)
        dflash = self.srt/"speculative/dflash_worker_v2.py"
        eagle = self.srt/"speculative/eagle_worker_v2.py"
        for path, name in [(self.dmtp, "DMTPWorkerV2"), (dflash, "DFlashWorkerV2"),
                           (eagle, "EagleDraftWorker")]:
            signature(path, name, "__init__").bind(None, server_args=None, gpu_id=0,
                                                   nccl_port=0, target_worker=None)
            signature(path, name, "alloc_memory_pool").bind(
                None, memory_pool_config=None, req_to_token_pool=None, token_to_kv_pool_allocator=None,
                sampling_params_pool=None)
        signature(eagle, "EagleDraftWorker", "_draft_extend_for_prefill").bind(
            None, None, None, None, None, iteration_ids=None)
        signature(eagle, "EagleDraftWorker", "_draft_extend_for_decode").bind(
            None, None, None, iteration_ids=None)
        for p, cls in ((dflash, "_SelectorDraftSampler"), (self.dmtp, "_DMTPSelectorDraftSampler")):
            signature(p, cls, "__call__").bind(None, None, None, None)
        signature(dflash, "_SelectorDraftSampler", "__init__").bind(
            None, draft_model=None, block_size=8, max_bs=1, device="cpu", sampling_enabled=True,
            sampling_params_table=None, acceptance_estimator=None, fused_select=None)
        signature(self.srt/"models/dflash.py", "DFlashHCAttention", "__init__").bind(
            None, config=None, layer_id=0, quant_config=None, prefix="")
        signature(self.srt/"models/dflash.py", "DFlashHCDecoderLayer", "forward").bind(
            None, None, None, None, None, input_conv=None)
        self.assertIn("Q4_CJK_TAPS", (self.srt/"models/qwen4_exp.py").read_text())

    def test_real_dual_anchor_methods_on_cpu(self):
        scope = dict(torch=torch, contextmanager=contextmanager, DFlashWorkerV2=object,
                     in_draft_model_scope=lambda f: f, EagleDraftRuntime=object,
                     ForceGreedy=lambda device:NS(flag=torch.tensor([False])),
                     get_spec=lambda:NS(speculative_dflash_draft_kv_ring=False))
        load_definitions(SOURCE/"python/sglang/srt/speculative/dspark_components/dspark_draft.py",
                         ["resolve_greedy_rows_by_slot"], scope)
        load_definitions(self.srt/"speculative/dflash_worker_v2.py", ["_SelectorDraftSampler"], scope)
        load_definitions(self.dmtp, ["_tail_lattice", "_T1Proposer", "_DMTPSelectorDraftSampler",
                                    "DMTPWorkerV2"], scope)
        state = NS(tokens=torch.zeros(4, dtype=torch.long), candidate_ids=torch.zeros(4, 2, dtype=torch.long),
                   q=torch.zeros(4, 2), residual=torch.zeros(4, 3))
        def topk(hidden, head, k):
            logits, ids = (hidden @ head).topk(k)
            return ids, logits, None
        scope["candidate_topk"] = topk
        proposer = scope["_T1Proposer"](
            mixer=NS(mix=lambda h:(h, None)), lm_head=torch.eye(3), conditioner=lambda h:h+1,
            top_k=2, state=state, max_bs=2, device="cpu")
        rows = torch.tensor([3, 1])
        greedy = torch.tensor([True, False])
        hidden = torch.tensor([[1., 3., 0.], [0., 1., 2.]])
        proposer.propose(hidden, rows, torch.ones(2), greedy, torch.tensor([0.9, 0.95]))
        self.assertEqual(state.tokens.tolist(), [0, 1, 0, 1])
        self.assertEqual(state.q[3].tolist(), [1., 0.])
        self.assertTrue(torch.allclose(state.q[1], torch.softmax(torch.tensor([2., 1.]), dim=0)))
        worker = object.__new__(scope["DMTPWorkerV2"])
        worker.block_size = 8
        worker._t1_state = state
        worker._aux_width = 5
        aux, hc = worker._split_target_hidden(torch.zeros(2, 9))
        self.assertEqual((aux.shape[1], hc.shape[1]), (5, 4))
        block = torch.full((2, 8), 7, dtype=torch.long)
        block[:, 0] = 6
        worker._fill_draft_block(NS(req_pool_indices=rows), block)
        self.assertEqual(block[0].tolist(), [6, 1] + [7]*6)
        embed = worker._condition_draft_embeds(torch.zeros(16, 3)).view(2, 8, 3)
        self.assertTrue(torch.equal(embed[:, 1], hidden+1))
        self.assertFalse(embed[:, [0, *range(2, 8)]].any())
        def lattice(**kw):
            self.assertTrue(torch.equal(kw["anchor_token_ids"], state.tokens[rows]))
            self.assertEqual(kw["hidden_states"].shape[1], 6)
            return kw["unary_logits"]
        def sample(**kw):
            self.assertEqual(kw["greedy_mask"].tolist(), [True, False])
            self.assertEqual(kw["temperatures"].tolist(), [1., 0.5])
            return kw["candidate_ids"][:, :, 0], kw["scores"].softmax(-1)
        selector = NS(top_k=2, build_lattice=lattice, sample_path=sample)
        model = NS(candidate_selector=selector, compute_candidates=lambda h:topk(h, torch.eye(3), 2)[:2])
        sampler = scope["_DMTPSelectorDraftSampler"](
            draft_model=model, block_size=8, max_bs=2, device="cpu", sampling_enabled=True,
            sampling_params_table=NS(temperatures=lambda idx:torch.tensor([1., 0.5]),
                                     top_ks=lambda idx:torch.tensor([1, 20])))
        sampler.candidate_out[:, 0].copy_(state.candidate_ids[rows])
        sampler.q_out[:, 0].copy_(state.q[rows])
        sampler(torch.randn(16, 3), block.flatten(), rows)
        self.assertTrue(torch.equal(sampler.out.view(2, 7)[:, 0], state.tokens[rows]))
        self.assertTrue(torch.allclose(sampler.q_out.sum(-1), torch.ones(2, 7)))
        self.assertTrue(torch.equal(sampler.q_out[:, 0], state.q[rows]))
        if CONFIG.exists():
            self.assertTrue(valid(CONFIG, bench.LOCK["dmtp"]["files"]["config.json"]))
            config = json.loads(CONFIG.read_text())["dflash_config"]
            worker.draft_model = NS(config=NS(dflash_config=config), mtp_prefix_conditioner=object())
            worker.block_size, worker.selector = 8, selector
            worker._is_domino = worker.use_compact_draft_cache = False
            worker._runtime = worker.lilicorr = worker._verify_planner = None
            worker._validate_draft()
            config["mtp_drop_anchor"] = True
            with self.assertRaisesRegex(ValueError, "dual-anchor"):
                worker._validate_draft()


if __name__ == "__main__":
    unittest.main()
