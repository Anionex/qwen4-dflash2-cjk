"""Move the same limited set of long-context updates earlier or spread them out."""
from collections import Counter
import hashlib
import json


def digest(v):
    return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def plans(short, mixed, start=800):
    if not len(short)==len(mixed) or not 0 < start < len(short):
        raise ValueError('mismatched length')
    def is_short(batch):
        if len({v['bucket'] for v in batch}) != 1:
            raise ValueError('bucket mixing in an update')
        return batch[0]['bucket']=='le4096'
    subset=mixed[:start]
    quick=[v for v in subset if is_short(v)]
    slow=[v for v in subset if not is_short(v)]
    if not quick or not slow or quick != short[:len(quick)]:
        raise ValueError('short visits, order, or anchors differ')
    n=len(short)
    active=short[:n-len(slow)]
    warm=subset+active[len(quick):]
    slots={((2*i+1)*n)//(2*len(slow)) for i in range(len(slow))}
    assert len(slots)==len(slow)
    fast_iter=iter(active)
    slow_iter=iter(slow)
    spread=[next(slow_iter if i in slots else fast_iter) for i in range(n)]
    assert len(warm)==len(spread)==n
    for plan in (warm,spread):
        assert [v for v in plan if is_short(v)]==active
        assert [v for v in plan if not is_short(v)]==slow
    counts=Counter(map(digest,warm))
    assert counts==Counter(map(digest,spread))
    return {'warm':warm,'spread':spread},dict(exact_update_multiset=digest(counts),
            selected_long_updates=len(slow),selected_short_updates=len(active),
            short_subsequence=digest(active),long_subsequence=digest(slow),cut=start)
