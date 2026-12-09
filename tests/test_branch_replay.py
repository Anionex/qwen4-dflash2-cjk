"""Synthetic checks for the untimed stock-linear tree replay."""
from pathlib import Path
import sys
from types import SimpleNamespace as Obj
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import branch_replay as replay


def fixture():
    return dict(input_ids=[2, 3], output_ids=[10, 11, 12, 13, 14, 15],
                params=dict(max_new_tokens=6), audit=dict(verify=2, truncated_tail=2),
                meta=dict(spec_correct_drafts_histogram=[0, 0, 1, 1]),
                tree=dict(route="tree", rounds=[[3, 3, 6, 3, 3, 4], [4, 0, 3, 5, 5, 2]]))


class ReplayTests(unittest.TestCase):
    def test_visible_tail_and_matching_prefix_blocks(self):
        row = fixture()
        steps = replay.schedule(row)
        self.assertEqual([(s["offset"], s["n"]) for s in steps], [(0, 3), (3, 2)])
        self.assertEqual([replay.category(steps[0], j) for j in range(3)],
                         ["anchor", "alternative_prefix", "alternative_prefix"])
        self.assertEqual([replay.category(steps[1], j) for j in range(2)],
                         ["anchor_after_move", "main_prefix"])
        row["tree"]["rounds"][1][0] = 3
        with self.assertRaisesRegex(ValueError, "reconcile"):
            replay.schedule(row)
        row = fixture()
        row["tree"]["route"] = "linear_eager"
        with self.assertRaisesRegex(ValueError, "ineligible"):
            replay.schedule(row)

    def test_mismatch_logged_before_forcing_and_continued_audit(self):
        class Verify:
            def __init__(self, tokens):
                self.draft_token = tokens

            def prepare_for_verify(self, *args, **kwargs):
                return self.draft_token.clone()

        class Worker:
            block_size = 8
            _verify_planner = None

            def __init__(self):
                self.block = 0
                self.verified = []

            def _accept_block(self, **kw):
                return "after-stop"

            def dump_info_records(self):
                return {}

            def forward_batch_generation(self, batch):
                if batch.forward_mode.is_extend():
                    return Obj(next_token_ids=torch.tensor([8]),
                               next_draft_input=Obj(bonus_tokens=torch.tensor([8])))
                inputs = torch.tensor([10+3*self.block]+[31]*7)
                self.verified.append(Verify(inputs).prepare_for_verify(batch, None).tolist())
                scores = torch.zeros((8, 32))
                expected = [[11, 17, 13], [14, 15]][self.block]
                for i, tok in enumerate(expected):
                    scores[i, tok] = 3.
                self.block += 1
                return self._accept_block(bs=1, candidates=inputs, next_token_logits=scores,
                                          prefix_lens=torch.tensor([2+3*(self.block-1)]))

        worker, row = Worker(), fixture()
        module = Obj(DFlashWorkerV2=Worker, DFlashVerifyInput=Verify, BlockAccept=Obj, SIMULATE_ACC_LEN=-1)
        replay.install(worker, module, [row])
        batch = Obj(forward_mode=Obj(is_idle=lambda: False, is_extend=lambda: True),
                    reqs=[Obj(rid="r1")], input_ids=torch.tensor(row["input_ids"]), prefix_lens=[0],
                    is_extend_in_batch=False, return_logprob=False, sampling_info=Obj(facts=Obj(all_greedy=True)))
        prefill = worker.forward_batch_generation(batch)
        self.assertEqual(int(prefill.next_token_ids), 10)
        self.assertEqual(int(prefill.next_draft_input.bonus_tokens), 10)
        batch.forward_mode.is_extend = lambda: False
        first, second = worker.forward_batch_generation(batch), worker.forward_batch_generation(batch)
        self.assertEqual(worker.verified, [[10, 11, 12]+[31]*5, [13, 14]+[31]*6])
        self.assertEqual(first.tokens[0, :3].tolist(), [11, 12, 13])
        self.assertEqual(second.tokens[0, :2].tolist(), [14, 15])
        self.assertEqual(worker._accept_block(), "after-stop")
        data = worker.dump_info_records()["linear_replay"]
        self.assertEqual(data["completed"], 2)
        self.assertEqual(sum(data["positions"].values()), 6)
        self.assertEqual(data["mismatches"], dict(prefill=1, alternative_prefix=1))
        self.assertEqual(data["errors"], [dict(offset=0, kind="prefill", logit_gap=None),
                                          dict(offset=2, kind="alternative_prefix", logit_gap=3.)])


if __name__ == "__main__":
    unittest.main()
