"""One anchor and seven unique nodes from four conditional DFlash2 paths.

The same fixed-shape tensor code runs in CPU tests and SGLang's draft graph.
Row zero is the already generated anchor. All tree indices are physical rows.
"""
from typing import NamedTuple

import torch
import torch.nn.functional as F

from branch_runtime import K, WIDTH, require


BUDGET = 2048
SCHEMA = "qwen4-dflash2-tree/v1"
POLICIES = ("mass7", "chain7")


def eligible(prompt_tokens, max_new_tokens):
    # Reserve a full verify window, including one abandoned overlap launch.
    return (type(prompt_tokens) is int and type(max_new_tokens) is int
            and 0 < prompt_tokens and 0 < max_new_tokens
            and prompt_tokens + max_new_tokens + 2*WIDTH <= BUDGET)


class Choice(NamedTuple):
    endpoint: torch.Tensor
    path: torch.Tensor
    depth: torch.Tensor
    tokens: torch.Tensor
    bonus: torch.Tensor


class Tree:
    def __init__(self, device, policy="mass7"):
        require(policy in POLICIES, "unknown tree policy")
        self.policy = policy
        self.nodes = torch.arange(WIDTH, dtype=torch.long, device=device)
        self.columns = torch.arange(BUDGET + 3, dtype=torch.long, device=device)
        self.forks = torch.arange(4, dtype=torch.long, device=device)
        self.depth = self.nodes.clone()
        self.lane = torch.zeros_like(self.nodes)
        self.paths = self.nodes.new_zeros((WIDTH, WIDTH))
        self.parents = torch.zeros_like(self.nodes)
        self.child = torch.empty((1, WIDTH), dtype=torch.int32, device=device)
        self.sibling = torch.empty_like(self.child)
        self.actual_parents = torch.empty_like(self.child)
        self.trigrams = self.nodes.new_zeros((WIDTH, 3))
        self.conv = self.nodes.new_zeros((WIDTH, 10))
        self.slots = torch.empty((WIDTH, self.columns.numel()), dtype=torch.int32, device=device)
        self._layout()
        self.actual_parents.copy_(self.parents[None])
        self.visible(self.nodes[:1])

    def _layout(self):
        # After two binary decisions the lane identifies the whole prefix.
        i, d, lane = self.nodes, self.depth, self.lane
        same = ((d[None, :] == 0) | (lane[:, None] == lane[None, :])
                | ((d[None, :] == 1) & ((lane[:, None] // 2) == (lane[None, :] // 2))))
        ancestry = same & (d[None, :] <= d[:, None])
        by_depth = ancestry[:, None, :] & (i[None, :, None] == d[None, None, :])
        self.paths.copy_(torch.where(by_depth, i[None, None, :], 0).amax(-1))
        self.parents.copy_(self.paths.gather(1, (d-1).clamp_min(0)[:, None]).flatten())
        # Native GDN's tree convolution reconstructs parent indices via these
        # first-child and next-sibling links. Its buffer must not alias ours.
        children = (i[:, None] == self.parents[None, :]) & (i[None, :] > 0)
        siblings = ((self.parents[:, None] == self.parents[None, :])
                    & (i[:, None] > 0) & (i[:, None] < i[None, :]))
        for links, output in ((children, self.child), (siblings, self.sibling)):
            first = torch.where(links, i[None, :], WIDTH).amin(1)
            output.copy_(torch.where(first == WIDTH, -1, first)[None])
        self.trigrams.copy_(self.window(2))
        self.conv.copy_(self.window(9))

    def window(self, history):
        """Indices into [prior history | tree nodes] for each path's last H+1 rows."""
        rel = self.depth[:, None] + self.columns[:history+1] - history
        return history + torch.where(rel < 0, rel, self.paths.gather(1, rel.clamp_min(0)))

    def propose(self, ids, scores):
        require(ids.shape == (1, 7, K) and scores.shape == (1, 7, K, K),
                "expected the unshifted seven-position top-16 selector")
        edges, tokens = scores[0], ids[0]
        best = edges.argmax(-1)
        runner = edges[:2].scatter(-1, best[:2, :, None], -float("inf")).argmax(-1)
        # Lexicographic lane order 00, 01, 10, 11. Position 2 is conditional
        # on each lane's own first pick. No greedy suffix is copied across forks.
        p = torch.where(self.forks < 2, best[0, :1], runner[0, :1])
        choices = [p]
        p = torch.where(self.forks % 2 == 0, best[1].index_select(0, p),
                        runner[1].index_select(0, p))
        choices.append(p)
        for j in range(2, WIDTH-1):
            p = best[j].index_select(0, p)
            choices.append(p)
        choices = torch.stack(choices)
        proposal = tokens.gather(1, choices)
        if self.policy == "chain7":
            return proposal[:, 0].contiguous()

        prev = torch.cat((choices.new_zeros((1, 4)), choices[:-1]))
        rows = edges.gather(1, prev[:, :, None].expand(-1, -1, K))
        probs = rows.float().softmax(-1).gather(2, choices[:, :, None]).squeeze(-1)
        mass = probs.nan_to_num(nan=0.).cumprod(0)
        # Depth-major stable order resolves ties exactly as proposal_study.
        # At depth one the odd lanes duplicate the preceding even lane.
        mass[0, 1::2] = -1
        take = mass.flatten().argsort(descending=True, stable=True)[:WIDTH-1]
        self.depth[1:].copy_(take // 4 + 1)
        self.lane[1:].copy_(take % 4)
        self._layout()
        return proposal.flatten().index_select(0, take)

    def visible(self, prefix):
        """Give every QSA row all past tokens and only the path to this node.

        The physical upper bound is prefix + row + 1, since ancestors precede
        children. SGLang's compact paged attention wants valid columns first.
        """
        cols = self.columns
        offset = cols - prefix.reshape(1)
        tail = self.paths.index_select(1, offset.clamp(0, WIDTH-1)) + prefix.reshape(1)
        self.slots.copy_(torch.where(offset < 0, cols, torch.where(
            offset <= self.depth[:, None], tail, -1)))
        return self.slots

    def choose(self, nodes, target):
        """Choose the deepest node whose every edge equals its parent's argmax."""
        require(nodes.numel() == target.numel() == WIDTH, "wrong verification width")
        target = target.reshape(-1).long()
        equal = nodes.reshape(-1) == target.index_select(0, self.parents)
        valid = (self.nodes == 0) | equal
        reached = valid.index_select(0, self.paths.flatten()).view(WIDTH, WIDTH).all(1)
        leaf = (reached.long() * self.depth).argmax().view(1)
        depth = self.depth.index_select(0, leaf)
        path = self.paths.index_select(0, leaf).flatten()
        # Every emitted token, including the bonus, comes from a target row.
        output = target.index_select(0, path)
        return Choice(leaf, path, depth, output.view(1, WIDTH), target.index_select(0, leaf))

    def ngrams(self, context):
        require(context.shape == (1, WIDTH+2), "expected one two-token PLE history")
        return context[0].index_select(0, self.trigrams.flatten()).view(WIDTH, 3).long()

    def convolution(self, x, weight, previous):
        """One causal, dilation-three PLE window per node, plus its next history."""
        require(x.ndim == 2 and x.shape[0] == WIDTH and weight.shape == (x.shape[1], 1, 4)
                and previous.shape == (1, x.shape[1], 9), "unsupported PLE convolution")
        bank = torch.cat((previous[0].T.to(x.dtype), x))
        windows = bank.index_select(0, self.conv.flatten()).view(WIDTH, 10, -1)
        windows = windows.transpose(1, 2).contiguous()
        filtered = F.conv1d(windows, weight.to(x.dtype), groups=x.shape[1], dilation=3)
        return F.silu(filtered.squeeze(2)), windows[:, :, 1:]


def compact(buffers, locs, choice):
    """Gather before writing, even if the source and destination rows overlap."""
    require(locs.numel() == WIDTH, "expected exactly eight target cache locations")
    locs = locs.view(-1).long()
    # Identity outside the committed segment avoids disturbing unselected slots.
    index = torch.arange(WIDTH, device=locs.device)
    src = locs.index_select(0, torch.where(index <= choice.depth, choice.path, index))
    for buf in buffers:
        buf.index_copy_(0, locs, buf.index_select(0, src))
