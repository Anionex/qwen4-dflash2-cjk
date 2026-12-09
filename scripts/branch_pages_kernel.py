"""A single short, unpadded tree. Preserve native BF16 KV and 64-token pages."""
import triton
import triton.language as tl


@triton.jit
def pack(K, V, NewK, NewV, Loc, Mapping, Requests, Lengths, Depth, Paths,
         Counts, Tables, PackedK, PackedV, MAP_STRIDE: tl.constexpr,
         NK_STRIDE: tl.constexpr, NV_STRIDE: tl.constexpr, B: tl.constexpr):
    tile, head = tl.program_id(0), tl.program_id(1)
    feat = head * 256 + tl.arange(0, 256)
    # QSA graph metadata counts the first row's anchor. The engine admits
    # only requests with P+8 <= 2048. Clamp the graph's dummy warm-up inputs.
    p = tl.minimum(2040, tl.maximum(tl.load(Lengths).to(tl.int32)-1, 0))
    base = p // 64 * 64
    req = tl.load(Requests).to(tl.int64)
    if tile < 2048 // B:
        # The whole pages of the committed prefix are identical for every
        # node. Gather each once into the first 32 scratch pages.
        if tile*B >= base:
            return
        pos = tile*B + tl.arange(0, B)
        slot = tl.load(Mapping + req*MAP_STRIDE + pos).to(tl.int64)
        source = slot[:, None]*512 + feat[None, :]
        dst = pos[:, None]*512 + feat[None, :]
        tl.store(PackedK + dst, tl.load(K + source))
        tl.store(PackedV + dst, tl.load(V + source))
    elif tile < 3072 // B:
        # Each of eight tails uses at most 63 old tokens + 8 path tokens.
        # A fresh key/value comes straight from its ancestor's physical row.
        local = tile - 2048 // B
        row = local // (128 // B)
        start = local % (128 // B) * B
        end = p-base + tl.load(Depth + row).to(tl.int32) + 1
        if start >= (end+63)//64*64:
            return
        col = start + tl.arange(0, B)
        pos = base+col
        old = pos < p
        valid = col < end
        slot = tl.load(Mapping + req*MAP_STRIDE + pos, mask=old, other=0).to(tl.int64)
        node = tl.load(Paths + row*8 + pos-p, mask=valid & ~old, other=0).to(tl.int64)
        historic = slot[:, None]*512 + feat[None, :]
        kptr = tl.where(old[:, None], K + historic, NewK + node[:, None]*NK_STRIDE + feat[None, :])
        vptr = tl.where(old[:, None], V + historic, NewV + node[:, None]*NV_STRIDE + feat[None, :])
        dst = (2048 + row*128 + col[:, None])*512 + feat[None, :]
        tl.store(PackedK + dst, tl.load(kptr, mask=valid[:, None], other=0.))
        tl.store(PackedV + dst, tl.load(vptr, mask=valid[:, None], other=0.))
    else:
        row = tile - 3072 // B
        loc = tl.load(Loc + row).to(tl.int64)
        # No other program reads these uncommitted physical cache slots.
        tl.store(K + loc*512 + feat, tl.load(NewK + row*NK_STRIDE + feat), mask=loc != 0)
        tl.store(V + loc*512 + feat, tl.load(NewV + row*NV_STRIDE + feat), mask=loc != 0)
        if head == 0:
            shared = base//64
            pages = tl.arange(0, 64)
            tail = tl.where(pages < shared+2, 32+2*row+pages-shared, 0)
            tl.store(Tables + row*33 + pages, tl.where(pages < shared, pages, tail), mask=pages < 33)
            tl.store(Counts + row, p + tl.load(Depth + row).to(tl.int32) + 1)
