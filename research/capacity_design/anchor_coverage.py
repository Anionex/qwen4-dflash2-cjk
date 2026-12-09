"""Place equal-length contiguous windows with complete coverage in each visit cycle."""
from collections import Counter
from math import ceil
from random import Random

class Coverage:
    def __init__(self,seed):
        self.seed=seed
        self.count=Counter()

    def draw(self,ident,first,supervised,count):
        n=supervised-1
        if not 0<count<=n or first<0:raise ValueError("ineligible coverage window")
        k=ceil(n/count)
        epoch,index=divmod(self.count[ident],k)
        rng=Random(f"coverage-v1/{self.seed}/{ident}/{epoch}")
        # A shifted grid avoids fixing the same overlap to the same positions forever.
        # The last tile reaches the final eligible position, with no uncovered holes.
        excess=k*count-n
        if k==1:starts=[0]
        else:
            overlaps=sorted([0,excess]+[rng.randrange(excess+1) for _ in range(k-2)])
            starts=[j*count-z for j,z in enumerate(overlaps)]
        assert starts[0]==0 and starts[-1]+count==n
        assert all(0<b-a<=count for a,b in zip(starts,starts[1:]))
        rng.shuffle(starts)
        self.count[ident]+=1
        start=first+starts[index]
        return list(range(start,start+count))
