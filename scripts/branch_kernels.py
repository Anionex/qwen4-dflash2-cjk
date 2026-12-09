"""Optional fixed-width CUDA kernels for the BS1 Qwen4 tree experiment."""
import triton
import triton.language as tl


@triton.jit
def layout(Depth, Lane, Paths, Parent, Child, Sibling, Trigrams, Conv):
    """One program per row. Four lanes differ only at depths one and two."""
    row = tl.program_id(0)
    col = tl.arange(0, 8)
    d = tl.load(Depth + row).to(tl.int32)
    lane = tl.load(Lane + row).to(tl.int32)
    ds = tl.load(Depth + col).to(tl.int32)
    lanes = tl.load(Lane + col).to(tl.int32)
    first = lanes // 2 == lane // 2
    same = lanes == lane
    ancestor = (ds <= d) & ((ds == 0) | ((ds == 1) & first) | same)
    paths = tl.sum(tl.where(ancestor[None, :] & (ds[None, :] == col[:, None]),
                            col[None, :], 0), axis=1)
    tl.store(Paths + row*8 + col, paths)
    parent = tl.sum(tl.where(ancestor & (ds == d-1), col, 0), axis=0)
    tl.store(Parent + row, parent)
    child = (ds == d+1) & ((d == 0) | ((d == 1) & first) | same)
    sibling = (col > row) & (ds == d) & ((d == 1) | ((d == 2) & first))
    c = tl.min(tl.where(child, col, 8), axis=0)
    s = tl.min(tl.where(sibling, col, 8), axis=0)
    tl.store(Child + row, tl.where(c == 8, -1, c))
    tl.store(Sibling + row, tl.where(s == 8, -1, s))
    # Both windows end at the current node. The trigram is the last three
    # columns of the ten-token convolution window with a seven-column shift.
    win = tl.arange(0, 16)
    relative = d + win - 9
    nodes = tl.sum(tl.where(ancestor[None, :] & (ds[None, :] == relative[:, None]),
                            col[None, :], 0), axis=1)
    indices = tl.where(relative < 0, relative, nodes)
    tl.store(Conv + row*10 + win, indices+9, mask=win < 10)
    tl.store(Trigrams + row*3 + win-7, indices+2, mask=(win >= 7) & (win < 10))


@triton.jit
def visible(Prefix, Depth, Paths, Slots, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)*BLOCK + tl.arange(0, BLOCK)
    p = tl.load(Prefix).to(tl.int32)
    relative = col-p
    d = tl.load(Depth + row).to(tl.int32)
    on_path = (relative >= 0) & (relative <= d)
    node = tl.load(Paths + row*8 + relative, mask=on_path, other=0).to(tl.int32)
    indices = tl.where(relative < 0, col, tl.where(on_path, p+node, -1))
    tl.store(Slots + row*2051 + col, indices, mask=col < 2051)


@triton.jit
def choose(Candidates, Target, Prefix, Parent, Depth, Paths,
           Endpoint, Path, Accepted, Tokens, Bonus, Length, NewLength):
    i = tl.arange(0, 8)
    paths = tl.load(Paths + i[:, None]*8 + i[None, :]).to(tl.int32)
    parents = tl.load(Parent + paths).to(tl.int32)
    # The root, also used for right padding, is the preceding verified bonus.
    correct = (paths == 0) | (tl.load(Candidates + paths) == tl.load(Target + parents))
    reachable = tl.sum((~correct).to(tl.int32), axis=1) == 0
    depth = tl.load(Depth + i).to(tl.int32)
    # Deepest reachable node. Ties use lowest row, as in torch.argmax.
    score = tl.max(tl.where(reachable, depth*8 + 7-i, -1), axis=0)
    winner = 7-score%8
    n = score//8
    path = tl.load(Paths + winner*8 + i).to(tl.int32)
    prefix = tl.load(Prefix)
    tl.store(Endpoint, winner)
    tl.store(Path + i, path)
    tl.store(Accepted, n)
    tl.store(Tokens + i, tl.load(Target + path))
    tl.store(Bonus, tl.load(Target + winner))
    tl.store(Length, n+1)
    tl.store(NewLength, prefix+n+1)


@triton.jit
def compact(Pointers, Slots, Path, Accepted, BLOCK: tl.constexpr):
    """Each program owns a disjoint channel slice across all eight slots."""
    i = tl.arange(0, 8)
    row = tl.load(Path + i).to(tl.int32)
    n = tl.load(Accepted).to(tl.int32)
    move = (i <= n) & (row != i)
    if tl.sum(move.to(tl.int32), axis=0) > 0:
        buf = tl.load(Pointers + tl.program_id(0)).to(tl.pointer_type(tl.bfloat16))
        col = tl.program_id(1)*BLOCK + tl.arange(0, BLOCK)
        src = tl.load(Slots + row).to(tl.int64)
        dst = tl.load(Slots + i).to(tl.int64)
        tile = tl.load(buf + src[:, None]*512 + col[None, :], mask=move[:, None], other=0.)
        # The destination of one row may be another row's source. No other
        # program touches these columns, even when the physical pages differ.
        tl.debug_barrier()
        tl.store(buf + dst[:, None]*512 + col[None, :], tile, mask=move[:, None])


@triton.jit
def record(Length, Prefix, NewLength, Endpoint, Accepted, Depth, Lane, Parent, Actual, Log):
    i = tl.arange(0, 8)
    which = tl.load(Endpoint).to(tl.int32)
    depth = tl.load(Depth + i).to(tl.int32)
    lane = tl.load(Lane + i).to(tl.int32)
    n = tl.load(Length)
    p = tl.load(Prefix)
    d = tl.load(Accepted)
    ok = (d+1 == n) & (tl.load(NewLength) == p+n)
    mismatch = tl.load(Parent + i) != tl.load(Actual + i)
    tl.store(Log, n)
    tl.store(Log+1, p)
    tl.store(Log+2, tl.load(Lane + which))
    tl.store(Log+3, which)
    tl.store(Log+4, tl.max(tl.where(lane == 0, depth, 0), axis=0))
    tl.store(Log+5, tl.max(depth, axis=0))
    tl.store(Log+6, tl.sum((lane != 0).to(tl.int32), axis=0))
    tl.store(Log+7, (tl.sum(mismatch.to(tl.int32), axis=0) == 0).to(tl.int32))
    tl.store(Log+8, ok.to(tl.int32))
    tl.store(Log+9, d)
