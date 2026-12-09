"""Synthetic CPU tests of the same tensor operations captured in the draft graph."""
from pathlib import Path
import sys
from types import SimpleNamespace as Obj
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import branch_bench as bb
import branch_runtime as br


def lattice(start=100, margin=0.25):
    ids = torch.arange(start, start + 7*16).view(1, 7, 16)
    scores = torch.full((1, 7, 16, 16), -9.0)
    scores[..., 0], scores[..., 1] = 1., 1.-margin
    # A different predecessor must change the conditional suffix.
    scores[0, 1, 1, 3] = 7.
    scores[0, 2, 3, 4] = 7.
    scores[0, 2, 1, 5] = 7.
    scores[0, 3, 5, 6] = 7.
    return ids, scores


def verify(path, target):
    """Linear verifier, with a bonus token even if the proposal was perfect."""
    n = next((i+1 for i, token in enumerate(path) if token != target[i]), 8)
    return torch.tensor(target[:n] + [777777]*(8-n)), torch.tensor([n], dtype=torch.int32)


def advance(state, path, target):
    out, n = verify(path, target)
    state.append(out, n, (state.n+n-1).int())
    return out[:int(n)].tolist()


def make(policy="both", prompt=(50, 51, 52, 53), anchor=54):
    s = br.BranchState("cpu", policy)
    s.begin("r1", torch.tensor(prompt), torch.tensor([anchor]))
    return s


class BranchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_two_independent_recoveries_and_conditioned_suffix(self):
        for j, bonus, expected in [(1, 101, 119), (2, 117, 137)]:
            with self.subTest(j=j):
                s = make("recover")
                p = s.propose(*lattice(), torch.tensor([54]))[0].tolist()
                self.assertEqual(p[:3], [100, 116, 132])
                self.assertEqual(s.pending.tolist(), [[101, 119, 136], [117, 137, 154]])
                advance(s, p, p[:j-1] + [bonus])
                ids, scores = lattice(1000)
                ids[0, 0, 1] = expected
                new = s.propose(ids, scores, torch.tensor([bonus]))[0].tolist()
                self.assertEqual(new[:3], [expected, 1019, 1036])
                advance(s, new, [expected, 999])
                snap = s.snapshot()
                self.assertEqual(snap["rounds"][-1], [2, 1, 0, j, 0, 0, 0])
                row = dict(meta=dict(id="r1", spec_verify_ct=2,
                                     spec_correct_drafts_histogram=[int(j == 1), 1+int(j == 2)]))
                totals = bb.summarize(snap, row, "recover")
                self.assertEqual((totals["recovered_votes"], totals["accepted"]), (1, 1))

    def test_second_position_recovery_requires_shared_prefix(self):
        for matched in (True, False):
            s = make("recover")
            p = s.propose(*lattice(), torch.tensor([54]))[0].tolist()
            advance(s, p, [101])
            ids, scores = lattice(1000)
            if matched:
                ids[0, 0, 0] = 119
            ids[0, 1, 1] = 136
            new = s.propose(ids, scores, torch.tensor([101]))[0].tolist()
            self.assertEqual(new[1], 136 if matched else 1016)
            if matched:
                self.assertEqual(new[2:4], [1037, 1054])

    def test_prompt_suffix_precedence_thresholds_and_rejected_vote(self):
        prompt = [2, 3, 4, 5, 6, 7, 101, 119, 5, 6, 7, 333, 2, 3, 4, 5, 6]
        s = make("ngram", prompt, 7)
        self.assertEqual(s._match()[0].tolist(), [101, 119])
        out = s.propose(*lattice(margin=1.5), torch.tensor([7]))[0].tolist()
        self.assertEqual(out[:3], [101, 119, 136])
        advance(s, out, [100])
        self.assertEqual(s.snapshot()["rounds"], [[1, 2, 0, 0, 1, 1, 1]])
        weak = make("ngram", [5, 6, 7, 101, 5, 6], 7)
        self.assertEqual(weak.propose(*lattice(margin=1.5), torch.tensor([7]))[0, 0].item(), 100)
        self.assertEqual(weak.propose(*lattice(), torch.tensor([7]))[0, 0].item(), 101)

    def test_no_unverified_tail_or_cross_request_reuse(self):
        s = make()
        p = s.propose(*lattice(), torch.tensor([54]))[0].tolist()
        advance(s, p, [101])
        self.assertEqual(s._match()[0].tolist(), [-1, -1])
        with self.assertRaisesRegex(ValueError, "matching branch prefill"):
            s.check_request("r2")
        s.begin("r2", torch.tensor([5, 6]), torch.tensor([101]))
        s.check_request("r2")
        ids, scores = lattice(1000)
        ids[0, 0, 1] = 119
        self.assertEqual(s.propose(ids, scores, torch.tensor([101]))[0, 0].item(), 1000)
        self.assertEqual((s.serial, s.steps, s.snapshot()["rounds"]), (2, 0, []))
        self.assertTrue((s.history[br.PAD+3:] == -1).all())

    def test_greedy_control_and_all_prefix_lengths(self):
        rng = torch.Generator().manual_seed(4)
        for n in range(1, 9):
            s = make("control", [5, 6, 7, 101, 5, 6], 7)
            ids, scores = lattice()
            scores[:, 1:] = torch.randint(-1, 2, scores[:, 1:].shape, generator=rng).float()
            p = s.propose(ids, scores, torch.tensor([7]))[0].tolist()
            ref = []
            parent = 0
            for i in range(7):
                parent = scores[0, i, parent].argmax().item()
                ref.append(ids[0, i, parent].item())
            self.assertEqual(p, ref)
            expected = ref[:n-1]+[9999]
            self.assertEqual(advance(s, p, expected), expected)
            self.assertEqual(s.snapshot()["rounds"][0][:3], [n, 0, 0])
            self.assertEqual(s.history[br.PAD+7:br.PAD+7+n].tolist(), expected)

    def test_stock_target_always_decides(self):
        target = ([101, 119, 199, 100, 117, 107, 58, 52, 53, 54]*11) + [37]
        for policy in br.POLICIES:
            s = make(policy, [52, 53, 54, 101, 119, 52, 53], 54)
            emitted = []
            while len(emitted) < len(target):
                anchor = emitted[-1] if emitted else 54
                p = s.propose(*lattice(), torch.tensor([anchor]))[0].tolist()
                emitted += advance(s, p, target[len(emitted):]+[999]*8)
            self.assertEqual(emitted[:len(target)], target)
            s.snapshot()

    def test_histogram_and_request_audit_exclude_overlap(self):
        snap = dict(schema=br.SCHEMA, serial=1, policy="both", rid="r1", eager=0,
                    rounds=[[2, 2, 0, 0, 1, 0, 0], [3, 1, 1, 1, 0, 0, 0]])
        row = dict(meta=dict(id="r1", spec_verify_ct=1, spec_correct_drafts_histogram=[0, 1]))
        info = bb.summarize(snap, row, "both")
        self.assertEqual((info["accepted"], info["discarded_overlap"]), (1, 1))
        row["meta"]["spec_correct_drafts_histogram"] = [1]
        with self.assertRaisesRegex(ValueError, "histograms"):
            bb.summarize(snap, row, "both")
        row["meta"]["id"] = "r2"
        with self.assertRaisesRegex(ValueError, "request ID"):
            bb.summarize(snap, row, "both")

    def test_injected_graph_and_eager_hooks(self):
        class Worker:
            block_size, device = 8, "cpu"
            selector = Obj(top_k=16)
            draft_model = Obj(shift_label=False, lm_head=None)
            _fused_select = _runtime = _verify_planner = _draft_sampler = None

            def dump_info_records(self):
                return None

            def forward_batch_generation(self, batch):
                if batch.forward_mode.is_extend():
                    return Obj(next_token_ids=torch.tensor([7]))
                sampler = self._selector_sampler_cls()
                sampler.out = torch.zeros(7, dtype=torch.long)
                sampler.draft_model = self.draft_model
                sampler(torch.zeros(8, 8), torch.tensor([7]*8), None)
                self.asserted = sampler.out.tolist()
                return Obj(next_token_ids=torch.tensor([101, 999]+[0]*6),
                           accept_lens=torch.tensor([2]), new_seq_lens=torch.tensor([8]))

        worker = Worker()
        fake = Obj(DFlashWorkerV2=Worker, _SelectorDraftSampler=object,
                   _selector_lattice=lambda *args: lattice(), SIMULATE_ACC_LEN=-1)
        state = br.install(worker, fake, "both")
        batch = Obj(forward_mode=Obj(is_idle=lambda: False, is_extend=lambda: True),
                    is_extend_in_batch=False, reqs=[Obj(rid="abc")], prefix_lens=[0], extend_lens=[6],
                    input_ids=torch.tensor([5, 6, 7, 101, 5, 6]),
                    sampling_info=Obj(facts=Obj(all_greedy=True)))
        worker.forward_batch_generation(batch)
        fallback = worker._propose_selector_block(draft_logits_output=Obj(hidden_states=torch.zeros(8, 8)),
                    bs=1, lm_head="head", anchor_token_ids=torch.tensor([7]), sampling_info=batch.sampling_info)
        batch.forward_mode.is_extend = lambda: False
        worker.forward_batch_generation(batch)
        self.assertEqual(worker.asserted, fallback[0].tolist())
        self.assertEqual(worker.asserted[:2], [101, 119])
        self.assertEqual(worker.dump_info_records()["branch"]["rounds"][0][:3], [2, 2, 0])
        self.assertEqual(state.eager, 1)
        batch.sampling_info.facts.all_greedy = False
        with self.assertRaisesRegex(ValueError, "greedy"):
            worker.forward_batch_generation(batch)


if __name__ == "__main__":
    unittest.main()
