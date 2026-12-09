"""Greedy alternative-path proposals for the pinned, single-request DFlash2 worker.

The target still verifies a single linear path. No alternate KV, QSA, PLE or
recurrent state is ever committed. All decode-time decisions stay on device.
"""
from functools import partial

import torch


WIDTH, K = 8, 16
POLICIES = ("control", "recover", "ngram", "both")
CAPACITY = 32768 + 64  # Includes room for abandoned overlap blocks.
PAD = 6
KEY = 65536
SCHEMA = "dflash2-branch/v1"


def require(ok, message):
    if not ok:
        raise ValueError(message)


class BranchState:
    """Fixed-address graph inputs and outputs for one uncached greedy request."""

    def __init__(self, device, policy):
        require(policy in POLICIES, "invalid branch policy")
        self.policy = policy
        self.rid = None
        self.serial = self.steps = 0
        self.eager = 0
        # history[PAD:PAD+n] is the entire visible prefix, including the anchor.
        # Scatter can write a complete block. Rows past n never enter a match.
        self.history = torch.full((PAD + CAPACITY + WIDTH,), -1, dtype=torch.long, device=device)
        self.n = self.history.new_zeros(1)
        self.commit = self.history.new_zeros(1)
        self.pending = self.history.new_full((2, 3), -1)
        self.trace = self.history.new_zeros(8)
        self.log = self.history.new_empty((CAPACITY, 12))
        self.starts = torch.arange(CAPACITY, dtype=torch.long, device=device)
        self.offsets = self.starts[:WIDTH]

    def begin(self, rid, prompt, first):
        p = prompt.numel()
        require(rid and 0 < p < 32768 and first.numel() == 1, "invalid branch prefill")
        self.rid = rid
        self.serial += 1
        self.steps = self.eager = 0
        self.commit.zero_()
        self.pending.fill_(-1)
        self.trace.zero_()
        self.history.fill_(-1)
        self.history[PAD:PAD+p].copy_(prompt.reshape(-1))
        self.history[PAD+p:PAD+p+1].copy_(first.reshape(-1))
        self.n.fill_(p+1)
        self.prompt_length = p

    def check_request(self, rid):
        require(self.rid is not None and self.rid == rid, "decode without matching branch prefill")

    def _match(self):
        """Longest of six/three exact tokens, breaking ties by latest continuation."""
        # r is the candidate continuation index. The padding makes r=0 safe.
        r, n = self.starts, self.n
        tail = self.history.index_select(0, n + self.offsets[:PAD])
        matches = self.history.unfold(0, PAD, 1)[:CAPACITY] == tail
        eligible = (r >= 3) & (r < n) & matches[:, 3:].all(1)
        strong = (r >= 6) & matches[:, :3].all(1)
        key = torch.where(eligible, r + KEY * strong.long(), -1).amax().view(1)
        where = key.clamp_min(0).remainder(KEY) + self.offsets[:2]
        pair = self.history.index_select(0, PAD + where)
        return torch.where((key >= 0) & (where < n), pair, -1), key >= KEY

    def propose(self, candidates, scores, anchor):
        """Walk the selector, then cache two alternate paths for the next round.

        Every lookup uses the actual chosen predecessor. Only the first two
        positions can switch from the conditional top pick to its runner-up.
        Tensor indexes stay one-dimensional to avoid GPU scalar extraction.
        """
        require(candidates.shape == (1, WIDTH-1, K) and scores.shape == (1, WIDTH-1, K, K)
                and anchor.numel() == 1, "expected one width-eight top-16 lattice")
        ids, edges = candidates[0], scores[0]
        best = edges.argmax(-1)
        # argmax (first occurrence) reproduces the stock greedy tie break.
        runner = edges[:2].scatter(-1, best[:2, :, None], -float("inf")).argmax(-1)
        lead = edges[:2].gather(-1, best[:2, :, None]).squeeze(-1).float()
        gap = lead - edges[:2].gather(-1, runner[:, :, None]).squeeze(-1).float()
        prev = self.pending.index_select(0, (self.commit - 1).clamp(0, 1))[0]
        recovered = (self.commit >= 1) & (self.commit <= 2) & (prev[:1] == anchor.reshape(-1))
        continuation = prev[1:]
        if self.policy in ("ngram", "both", "control"):
            match, strong = self._match()
        else:
            match = self.pending.new_full((2,), -1)
            strong = recovered & False
        valid_prior = recovered & (self.policy in ("recover", "both"))
        valid_match = (match[:1] >= 0) & (self.policy in ("ngram", "both"))
        # Confidence margins are in conditional selector logit units.
        bound = torch.where(strong, 2.0, 0.5)
        chosen, other, original, reasons = [], [], [], []
        parent = self.offsets[:1]
        for j in range(2):
            main = best[j].index_select(0, parent)
            alt = runner[j].index_select(0, parent)
            delta = gap[j].index_select(0, parent)
            alt_id = ids[j].index_select(0, alt)
            by_match = valid_match & (delta <= bound) & (alt_id == match[j:j+1])
            by_prior = valid_prior & (delta <= 0.5) & (alt_id == continuation[j:j+1])
            change = by_match | by_prior
            reasons.append(torch.where(by_match, 2, by_prior.long()))
            original.append(ids[j].index_select(0, main))
            other.append(torch.where(change, main, alt))
            parent = torch.where(change, alt, main)
            token = ids[j].index_select(0, parent)
            chosen.append(token)
            # A continuation can only vote while its own prefix survives.
            valid_prior = valid_prior & (token == continuation[j:j+1])
            valid_match = valid_match & (token == match[j:j+1])
        for j in range(2, WIDTH-1):
            parent = best[j].index_select(0, parent)
            chosen.append(ids[j].index_select(0, parent))

        # Each of the two siblings gets its own two-token conditional rollout.
        # These rows are advice only if the verifier later returns that sibling.
        branches = []
        for j, sibling in enumerate(other):
            branch = [ids[j].index_select(0, sibling)]
            for d in (j+1, j+2):
                sibling = best[d].index_select(0, sibling)
                branch.append(ids[d].index_select(0, sibling))
            branches.extend(branch)
        self.pending.copy_(torch.cat(branches).view(2, 3))
        ok = self.history.index_select(0, (self.n + PAD - 1).clamp_min(0)) == anchor.reshape(-1)
        self.trace.copy_(torch.cat([*original, *reasons, recovered.long() * self.commit,
                                    (match[:1] >= 0).long(), strong.long(), ok.long()]))
        return torch.cat(chosen).view(1, WIDTH-1)

    def append(self, tokens, commit_lens, new_seq_lens):
        """Advance only by the verifier's accepted draft tokens and bonus."""
        require(self.steps < CAPACITY and tokens.numel() == WIDTH
                and commit_lens.numel() == new_seq_lens.numel() == 1, "bad branch commit")
        emitted = tokens.reshape(-1)
        self.history.scatter_(0, self.n + PAD + self.offsets, emitted.long())
        self.commit.copy_(commit_lens.reshape(-1))
        self.n.copy_(new_seq_lens.reshape(-1)).add_(1)
        torch.cat((self.trace, self.commit, self.n, emitted[:2]), out=self.log[self.steps])
        self.steps += 1

    def snapshot(self):
        """Read only outside timed generation. No token IDs leave the worker."""
        if self.log.is_cuda:
            torch.cuda.synchronize(self.log.device)
        rows = []
        expected = getattr(self, "prompt_length", 0) + 1
        for a, b, x, y, recovered, match, strong, ok, n, end, out1, out2 in self.log[:self.steps].tolist():
            expected += n
            require(ok == 1 and 1 <= n <= WIDTH and expected == end <= CAPACITY,
                    "branch history or target anchor lost alignment")
            # At a rejection, the target bonus reports whether the unmodified
            # conditional top pick would have been right at this exact prefix.
            lost = int((x and n == 1 and out1 == a) or (y and n == 2 and out2 == b))
            rows.append([n, x, y, recovered, match, strong, lost])
        return dict(schema=SCHEMA, policy=self.policy, serial=self.serial,
                    rid=self.rid, rounds=rows, eager=self.eager)


def install(worker, module, policy):
    """Attach the proposal hooks after worker construction and before graph capture."""
    require(type(worker) is module.DFlashWorkerV2 and worker.block_size == WIDTH
            and worker.selector is not None and worker.selector.top_k == K
            and not worker.draft_model.shift_label and worker._fused_select is None
            and worker._runtime is None and worker._verify_planner is None
            and worker._draft_sampler is None and module.SIMULATE_ACC_LEN <= 0,
            "requires the unbound TP1 DFlash2 selector before graph capture")
    state = BranchState(worker.device, policy)
    forward = worker.forward_batch_generation
    dump = worker.dump_info_records

    class BranchSampler(module._SelectorDraftSampler):
        def __call__(self, hidden_states, input_ids, req_pool_indices):
            if hidden_states.shape[0] != WIDTH:
                return super().__call__(hidden_states, input_ids, req_pool_indices)
            anchor = input_ids.reshape(-1)[:1]
            ids, scores = module._selector_lattice(
                self.draft_model, hidden_states.view(1, WIDTH, -1), anchor)
            self.out[:WIDTH-1].copy_(state.propose(ids, scores, anchor).reshape(-1))

    def eager(*, draft_logits_output, bs, lm_head, anchor_token_ids, sampling_info):
        require(bs == 1 and sampling_info.facts.all_greedy, "non-greedy branch fallback")
        if worker.draft_model.lm_head is None:
            worker.draft_model.lm_head = lm_head
        ids, scores = module._selector_lattice(
            worker.draft_model, draft_logits_output.hidden_states.view(1, WIDTH, -1),
            anchor_token_ids)
        state.eager += 1
        return state.propose(ids, scores, anchor_token_ids)

    def dispatch(batch, *args, **kwargs):
        if batch.forward_mode.is_idle():
            return forward(batch, *args, **kwargs)
        require(len(batch.reqs) == 1 and batch.sampling_info.facts.all_greedy,
                "branch prototype requires single-request greedy verification")
        rid = batch.reqs[0].rid
        prefill = batch.forward_mode.is_extend() or batch.is_extend_in_batch
        if prefill:
            prompt = batch.input_ids.reshape(-1)
            require(list(batch.prefix_lens) == [0] and list(batch.extend_lens) == [prompt.numel()],
                    "branch requires full uncached prefill")
        else:
            state.check_request(rid)
        result = forward(batch, *args, **kwargs)
        if prefill:
            state.begin(rid, prompt, result.next_token_ids)
        else:
            state.append(result.next_token_ids, result.accept_lens, result.new_seq_lens)
        return result

    def info():
        return {**(dump() or {}), "branch": state.snapshot()}

    worker._selector_sampler_cls = BranchSampler
    worker._propose_selector_block = eager
    worker.forward_batch_generation = dispatch
    worker.dump_info_records = info
    return state


def branch_scheduler(policy, *args, **kwargs):
    from sglang.srt.managers import scheduler
    initialize = scheduler.Scheduler.maybe_init_draft_worker

    def init(instance):
        initialize(instance)
        from sglang.srt.speculative import dflash_worker_v2
        install(instance.draft_worker, dflash_worker_v2, policy)

    scheduler.Scheduler.maybe_init_draft_worker = init
    return scheduler.run_scheduler_process(*args, **kwargs)


def engine_class(base, policy):
    class BranchEngine(base):
        run_scheduler_process_func = staticmethod(partial(branch_scheduler, policy))
    return BranchEngine
