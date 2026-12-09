"""CPU-only graph primitives, independent causal references and worker contracts."""
from pathlib import Path
import sys
from types import SimpleNamespace as Obj
import unittest

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import branch_engine as be
import branch_tree as bt
import branch_tree_bench as bench
from proposal_study import anchor_stats


def sample(seed=None):
    ids = torch.arange(100, 100+7*16).reshape(1, 7, 16)
    logits = torch.zeros((1, 7, 16, 16))
    if seed is not None:
        logits.normal_(generator=torch.Generator().manual_seed(seed)).mul_(4.)
    return ids, logits


def paths(ids, scores):
    """Scalar walks and explicit tuple deduplication, independent of the layout code."""
    walks, masses, unique = [], [], {}
    for left, right in ((0, 0), (0, 1), (1, 0), (1, 1)):
        prev, path, probs = 0, [], []
        for pos, rank in enumerate((left, right, 0, 0, 0, 0, 0)):
            row = scores[0, pos, prev]
            prev = sorted(range(16), key=lambda i: -float(row[i]))[rank]
            probs.append(row.softmax(-1)[prev])
            path.append(int(ids[0, pos, prev]))
        mass = torch.stack(probs).cumprod(0).tolist()
        walks.append(path)
        masses.append(mass)
        for d in range(1, 8):
            unique.setdefault(tuple(path[:d]), mass[d-1])
    order = sorted(unique, key=lambda p: (-unique[p], len(p)))
    return walks, masses, order[:7]


def native_parents(tree):
    """Mirror the SGLang causal_conv1d first-child / sibling traversal."""
    parents = [0]*8
    for i, (child, sibling) in enumerate(zip(tree.child[0].tolist(), tree.sibling[0].tolist())):
        if child >= 0:
            parents[child] = i
        if sibling >= 0:
            parents[sibling] = parents[i]
    return parents


def request(p=32, cap=128):
    facts = Obj(all_greedy=True, grammar=False, watermark=False,
                penalties=False, logit_bias=False, custom_logit_processor=False)
    return Obj(forward_mode=Obj(is_idle=lambda: False, is_extend=lambda: True),
               is_extend_in_batch=False, reqs=[Obj(rid="r1", sampling_params=Obj(max_new_tokens=cap))],
               prefix_lens=[0], extend_lens=[p], sampling_info=Obj(facts=facts),
               input_ids=torch.arange(p), hisparse_coordinator=None, return_logprob=False,
               mamba_track_indices=None, req_pool_indices=torch.tensor([1]))


class TreeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_mass_rank_and_each_branch_against_tuple_reference(self):
        tree = bt.Tree("cpu")
        walked = set()
        for seed in [None, *range(18)]:
            ids, scores = sample(seed)
            walks, masses, ref = paths(ids, scores)
            tokens = torch.cat((torch.tensor([99]), tree.propose(ids, scores)))
            parents = native_parents(tree)
            self.assertEqual(parents, tree.parents.tolist())
            self.assertEqual(len(set(ref)), 7)
            for node, prefix in enumerate([(), *ref]):
                d = len(prefix)
                path = tree.paths[node, :d+1].tolist()
                self.assertEqual((path[0], path[-1], int(tree.depth[node])), (0, node, d))
                self.assertEqual(tokens[path[1:]].tolist(), list(prefix))
                if node:
                    self.assertLess(parents[node], node)
                    self.assertEqual(path[-2], parents[node])
                target = torch.full((8,), 9999)
                target[path[:-1]] = tokens[path[1:]]
                result = tree.choose(tokens, target)
                self.assertEqual(int(result.endpoint), node)
                self.assertEqual(result.tokens[0, :d+1].tolist(), [*prefix, 9999])
                self.assertEqual(int(result.bonus), 9999)
                self.assertEqual(anchor_stats(walks, masses, [*prefix, 9999])[3], d)
                walked.add(int(tree.lane[node]))
            control = bt.Tree("cpu", "chain7")
            self.assertEqual(control.propose(ids, scores).tolist(), walks[0])
            self.assertEqual(control.parents.tolist(), [0, 0, 1, 2, 3, 4, 5, 6])
        self.assertEqual(walked, {0, 1, 2, 3})

    def test_unreachable_descendants_never_win(self):
        tree = bt.Tree("cpu")
        nodes = torch.cat((torch.tensor([99]), tree.propose(*sample())))
        target = torch.full((8,), 999)
        target[1] = nodes[3]
        target[3] = nodes[7]
        self.assertEqual(int(tree.choose(nodes, target).endpoint), 0)
        target[0] = nodes[2]
        self.assertEqual(int(tree.choose(nodes, target).endpoint), 2)

    def test_all_ancestors_and_no_sibling_in_qsa_ple_or_gdn(self):
        rng = torch.Generator().manual_seed(123)
        tree = bt.Tree("cpu")
        for seed in [None, 1, 5, 7, 42]:
            nodes = torch.cat((torch.tensor([99]), tree.propose(*sample(seed))))
            parents = native_parents(tree)
            for base in [1, 21, 1904, 2040]:
                slots = tree.visible(torch.tensor([base])).tolist()
                for row, indices in enumerate(slots):
                    path = [row]
                    while path[0]:
                        path.insert(0, parents[path[0]])
                    unique = list(range(base)) + [base+i for i in path]
                    self.assertEqual(indices, unique+[-1]*(2051-len(unique)))
                    self.assertLess(max(unique), base+row+1)
            context = torch.cat((torch.tensor([-2, -1]), nodes))
            trigrams = tree.ngrams(context[None])
            old = torch.randn(1, 11, 9, generator=rng)
            x = torch.randn(8, 11, generator=rng)
            weights = torch.randn(11, 1, 4, generator=rng)
            out, histories = tree.convolution(x, weights, old)
            states = []
            for row in range(8):
                path = [row]
                while path[0]:
                    path.insert(0, parents[path[0]])
                self.assertEqual(trigrams[row].tolist(), ([-2, -1]+nodes[path].tolist())[-3:])
                channel = torch.cat((old, x[path].T.unsqueeze(0)), dim=2)
                ref = F.silu(F.conv1d(channel, weights, groups=11, dilation=3))
                torch.testing.assert_close(ref[0, :, -1], out[row])
                torch.testing.assert_close(channel[0, :, -9:], histories[row])
                # A stateful recurrence exposes even a single wrong parent.
                value = x[row] + (states[parents[row]]*.37 if row else 0)
                states.append(value)
                cumulative = 0
                for token in path:
                    cumulative = cumulative*.37 + x[token]
                torch.testing.assert_close(cumulative, value)

    def test_overlapping_kv_compaction_from_physical_winning_path(self):
        tree = bt.Tree("cpu")
        nodes = torch.cat((torch.tensor([99]), tree.propose(*sample())))
        target = torch.full((8,), 999)
        target[0], target[2] = nodes[2], nodes[6]
        win = tree.choose(nodes, target)
        self.assertEqual(win.path[:3].tolist(), [0, 2, 6])
        slots = torch.tensor([9, 3, 15, 4, 12, 6, 1, 20], dtype=torch.int32)
        kv = [torch.arange(21*4).reshape(21, 2, 2) + i*500 for i in range(20)]
        before = [buf.clone() for buf in kv]
        bt.compact(kv, slots, win)
        for buf, ref in zip(kv, before):
            ref[slots[:3]] = ref[slots[[0, 2, 6]]].clone()
            torch.testing.assert_close(buf, ref)

    def test_route_and_restore_on_failure(self):
        self.assertTrue(bt.eligible(1904, 128))
        self.assertFalse(bt.eligible(1905, 128))
        self.assertFalse(bt.eligible(0, 128))
        a, b = Obj(decode_cuda_graph_runner="a"), Obj(decode_cuda_graph_runner="b")
        with self.assertRaises(ArithmeticError), be.linear_eager(a, b):
            self.assertIsNone(a.decode_cuda_graph_runner)
            self.assertIsNone(b.decode_cuda_graph_runner)
            raise ArithmeticError()
        self.assertEqual((a.decode_cuda_graph_runner, b.decode_cuda_graph_runner), ("a", "b"))
        ctx = be.Session("cpu", "mass7")
        ctx.begin("r1", 1904, 128)
        ctx.steps, ctx.eager, ctx.eager_target = 10, 2, 3
        with self.assertRaisesRegex(ValueError, "matching prefill"):
            ctx.start_round("r2")
        ctx.begin("r2", 1905, 128)
        self.assertEqual(ctx.snapshot(), dict(schema=bt.SCHEMA, serial=2, rid="r2", policy="mass7",
                                              tree=False, prompt=1905, cap=128, rounds=[], eager=0, eager_target=0))

    def test_report_reconciles_histogram_route_and_overlap(self):
        snap = dict(schema=bt.SCHEMA, policy="mass7", rid="r1", serial=3, tree=True,
                    prompt=128, cap=64, eager=0, eager_target=0,
                    rounds=[[3, 3, 6, 3, 3, 4], [2, 0, 1, 3, 3, 4], [3, 1, 4, 3, 3, 4]])
        row = dict(input_tokens=128, params=dict(max_new_tokens=64),
                   meta=dict(id="r1", spec_verify_ct=2, spec_correct_drafts_histogram=[0, 1, 1]))
        out = bench.summarize(snap, row, "mass7")
        self.assertEqual([out[k] for k in ("alternative_wins", "both_forks_win", "discarded_overlap",
                                             "accepted_alternative_tokens", "noncontiguous_commits")],
                         [1, 1, 1, 2, 1])
        row["meta"]["spec_correct_drafts_histogram"] = [1, 1]
        with self.assertRaisesRegex(ValueError, "histograms"):
            bench.summarize(snap, row, "mass7")
        row["input_tokens"] = snap["prompt"] = 2000
        with self.assertRaisesRegex(ValueError, "route"):
            bench.summarize(snap, row, "mass7")
        snap.update(tree=False, rounds=[])
        self.assertEqual(bench.summarize(snap, row, "mass7")["route"], "linear_eager")

    def test_worker_uses_a_noncontiguous_winning_branch_and_resets(self):
        slots = torch.tensor([9, 3, 15, 4, 12, 6, 1, 20])

        class Verify:
            draft_token_num = 8
            positions = torch.arange(32, 40)

            def prepare_for_verify(self, batch, target_worker, **kw):
                return Obj(out_cache_loc=slots), True

        class Worker:
            block_size, device = 8, "cpu"
            selector = Obj(top_k=16)
            draft_model = Obj(shift_label=False, lm_head=None)
            _fused_select = _runtime = _verify_planner = _draft_sampler = None
            _need_mamba_verify_commit = True
            draft_model_runner = Obj(decode_cuda_graph_runner="draft")

            def __init__(self):
                def update(**kwargs):
                    self.last_step = kwargs["last_correct_step_indices"].item()
                backend = Obj(update_mamba_state_after_mtp_verify=update)
                self.runner = Obj(attn_backend=backend, model=0, decode_cuda_graph_runner="target")
                self.target_worker = Obj(model_runner=self.runner)

            def dump_info_records(self):
                return dict(original=True)

            def _append_target_hidden_decode(self, **kw):
                self.selected = kw["target_hidden"][:3].flatten().tolist()

            def _unused(self, **kw):
                raise AssertionError("unexpected linear fallback")

            _update_target_mamba_state_after_verify = _propose_selector_block = _accept_block = _unused

            def forward_batch_generation(self, batch):
                if batch.forward_mode.is_extend():
                    return Obj(next_token_ids=torch.tensor([99]))
                if not self.runner.decode_cuda_graph_runner:
                    self.fallback = self.draft_model_runner.decode_cuda_graph_runner is None
                    return Obj()
                selector = self._selector_sampler_cls()
                selector.draft_model = self.draft_model
                selector.out = torch.zeros(7, dtype=torch.long)
                selector(torch.zeros(8, 8), torch.zeros(8), None)
                nodes = torch.cat((torch.tensor([99]), selector.out))
                verify = Verify()
                verify.prepare_for_verify(batch, self.target_worker)
                self.positions = verify.positions.tolist()
                ctx.tree.actual_parents[0].copy_(torch.tensor(native_parents(ctx.tree)))
                target = torch.full((8,), 10)
                target[0], target[2] = nodes[2], nodes[6]
                scores = F.one_hot(target, 256).float()
                decision = self._accept_block(bs=1, next_token_logits=scores, candidates=nodes,
                                              prefix_lens=torch.tensor([32]))
                self._update_target_mamba_state_after_verify(batch=batch, commit_lens=decision.accept_lens)
                self._append_target_hidden_decode(target_hidden=torch.arange(8).view(8, 1))
                return decision

        worker = Worker()
        fake = Obj(DFlashWorkerV2=Worker, _SelectorDraftSampler=object, _selector_lattice=lambda *a: sample(),
                   SIMULATE_ACC_LEN=-1, get_parallel=lambda: Obj(attn_dp_enabled=False),
                   DFlashVerifyInput=Verify, BlockAccept=Obj)
        ctx = be.install_worker(worker, fake, "mass7", None)
        ctx.buffers = [torch.arange(21)]
        batch = request()
        worker.forward_batch_generation(batch)
        batch.forward_mode.is_extend = lambda: False
        result = worker.forward_batch_generation(batch)
        self.assertEqual(worker.last_step, 6)
        self.assertEqual(worker.selected, [0, 2, 6])
        self.assertEqual(worker.positions, [32, 33, 33, 34, 34, 34, 34, 35])
        self.assertEqual(Verify.positions.tolist(), list(range(32, 40)))
        self.assertEqual(ctx.buffers[0][slots[:3]].tolist(), [9, 15, 1])
        self.assertEqual(result.tokens[0, :3].tolist(), [101, 117, 10])
        info = worker.dump_info_records()
        self.assertTrue(info["original"])
        self.assertEqual(info["tree"]["rounds"], [[3, 3, 6, 3, 3, 4]])
        ctx.log[0, 7] = 0
        with self.assertRaisesRegex(ValueError, "GDN parent"):
            ctx.snapshot()
        batch = request(2000, 128)
        batch.reqs[0].rid = "r2"
        worker.forward_batch_generation(batch)
        batch.forward_mode.is_extend = lambda: False
        worker.forward_batch_generation(batch)
        self.assertTrue(worker.fallback)
        self.assertFalse(ctx.active)
        self.assertEqual(ctx.snapshot()["rounds"], [])
        self.assertEqual(worker.runner.decode_cuda_graph_runner, "target")
        for key in ("grammar", "logit_bias", "penalties", "watermark", "custom_logit_processor"):
            setattr(batch.sampling_info.facts, key, True)
            with self.assertRaisesRegex(ValueError, "plain single-request greedy"):
                worker.forward_batch_generation(batch)
            setattr(batch.sampling_info.facts, key, False)
        batch.sampling_info.facts.all_greedy = False
        with self.assertRaisesRegex(ValueError, "greedy"):
            worker.forward_batch_generation(batch)

    def test_attention_hooks_and_inactive_route(self):
        ctx = be.Session("cpu", "mass7")
        tree = ctx.tree
        tree.propose(*sample())
        tree.visible(torch.tensor([20]))
        mode = Obj(is_target_verify=lambda: True)
        fb = Obj(forward_mode=mode, positions=20+tree.depth, spec_info=Obj(draft_token_num=8))
        x = torch.arange(24).reshape(8, 3).float()
        previous = torch.arange(54).reshape(2, 3, 9).float()
        scratch = torch.full((2, 8, 3, 9), -1.)
        histories = []
        view = Obj(layer_cache=lambda i: previous, layer_intermediate_cache=lambda i: scratch)
        ngram = Obj(set_intermediate_context=lambda *args: histories.append(args))
        router = Obj(read=lambda *a: Obj(view=view, view_layer_id=0), part_view=lambda k: ngram)
        pool = Obj(layer_router=router)
        state = Obj(intermediate_conv_window=[torch.zeros(2, 8, 3, 3)],
                    intermediate_ssm=torch.zeros(2, 8, 2), intermediate_ssm_u=None,
                    replayssm_d=None, replayssm_rawv=None)
        ple_batch = Obj(ngram_context=torch.arange(10).view(1, 10), processed_tokens=8,
                        mode=mode, tokens_per_seq=8, valid_tokens=torch.ones(8, dtype=torch.bool),
                        ngram_eos_token_id=0, state_indices=torch.tensor([1]), intermediate_state_indices=None)

        class Attention:
            indexer = Obj(token_topk=2048, block_topk=512, compress_ratio=4)

            def _compute_qsa_topk_indices(self, *args):
                return "linear"

        class QSA:
            def _metadata_from_forward_batch(self, forward_batch):
                return (forward_batch.positions+1).tolist()

        class PLE:
            short_conv_dilation, short_conv_state_len, layer_id = 3, 9, 2
            conv1d = Obj(weight=torch.ones(3, 1, 4))

            def _short_conv(self, *a):
                return "linear"

        class GDN:
            forward_metadata = Obj(retrieve_next_token=None, retrieve_next_sibling=None,
                                   retrieve_parent_token=None)
            _use_strided_target_verify_qkv = False
            kernel_dispatcher = Obj(target_verify_supports_strided_qkv=lambda x: True)

            def state_layer_cache(self, layer):
                return state

            def forward_extend(self, layer, forward_batch, *args, **kwargs):
                meta = self.forward_metadata
                return (meta.retrieve_next_token, meta.retrieve_next_sibling,
                        meta.retrieve_parent_token, self._use_strided_target_verify_qkv)

        q = Obj(Qwen4ExpAttentionDecoderLayer=Attention, Qwen4ExpPLELayer=PLE,
                _prepare_ple_batch=lambda *a, **kw: ple_batch, _commit_ple_batch=lambda *a: "linear",
                get_req_to_token_pool=lambda: pool, get_token_to_kv_pool=lambda: pool,
                NGRAM_PART=1, SHORT_CONV_PART=2)
        short = Obj(can_fuse_qwen4_verify_conv=lambda *a: True)
        be.install_attention(ctx, q, short, GDN, QSA)
        self.assertEqual(QSA()._metadata_from_forward_batch(fb), list(range(21, 29)))
        self.assertEqual(fb.positions.tolist(), [20, 21, 21, 22, 22, 22, 22, 23])
        slots = Attention()._compute_qsa_topk_indices(x, fb.positions, fb)
        self.assertEqual(slots[6, 20:24].tolist(), [20, 22, 26, -1])
        layer = GDN()
        child, sibling, actual, strided = layer.forward_extend(Obj(layer_id=0), fb)
        self.assertIs(child, tree.child)
        self.assertIs(sibling, tree.sibling)
        self.assertIs(actual, tree.actual_parents)
        self.assertTrue(strided)
        self.assertFalse(layer._use_strided_target_verify_qkv)
        self.assertIsNone(layer.forward_metadata.retrieve_parent_token)
        state.intermediate_ssm_u = torch.tensor(1)
        with self.assertRaisesRegex(ValueError, "FP32 GDN"):
            layer.forward_extend(Obj(layer_id=0), fb)
        batch = q._prepare_ple_batch(x, fb)
        self.assertEqual(pool.ple_window_cache[1][6].tolist(), [2, 4, 8])
        q._commit_ple_batch(batch, fb)
        self.assertEqual(histories[-1][0][0, 6].tolist(), [4, 8])
        self.assertFalse(short.can_fuse_qwen4_verify_conv())
        output = PLE()._short_conv(x, fb, batch)
        reference, saved = tree.convolution(x, PLE.conv1d.weight, previous[1:2])
        torch.testing.assert_close(reference, output)
        torch.testing.assert_close(scratch[0], saved)
        self.assertTrue((scratch[1] == -1).all())
        batch.intermediate_state_indices = torch.tensor([1], dtype=torch.int32)
        PLE()._short_conv(x, fb, batch)
        torch.testing.assert_close(scratch[1], saved)
        ctx.active = False
        self.assertEqual(Attention()._compute_qsa_topk_indices(x, fb.positions, fb), "linear")
        self.assertTrue(short.can_fuse_qwen4_verify_conv())
        self.assertEqual(q._commit_ple_batch(batch, fb), "linear")
        self.assertEqual(PLE()._short_conv(x, fb, batch), "linear")
        self.assertEqual(layer.forward_extend(Obj(layer_id=0), fb), (None, None, None, False))
        self.assertEqual(QSA()._metadata_from_forward_batch(fb), (fb.positions+1).tolist())


if __name__ == "__main__":
    unittest.main()
