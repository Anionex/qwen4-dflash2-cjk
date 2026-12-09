"""Spend one visit on each 24-anchor tile before repeating a language pool."""
from collections import Counter,defaultdict
from math import ceil
from random import Random


def build(records,seed,steps,batch,width,weights,buckets,bucket):
    """Use the available long tiles once. Fill each language quota with short tiles."""
    if sum(weights.values())!=100 or any(steps*batch*p%100 for p in weights.values()):
        raise ValueError('language quotas must be integral')
    pools=defaultdict(list)
    for r in sorted(records,key=lambda r:r.id):
        if r.supervised>width:
            pools[bucket(r.length),r.lang].append(r)
    visits=defaultdict(list)
    counts={}
    for lang,p in weights.items():
        remaining=steps*batch*p//100
        for b in [*buckets[1:],buckets[0]]:
            rows=pools[b,lang]
            total=sum(ceil((r.supervised-1)/width) for r in rows)
            want=remaining if b==buckets[0] else total
            if want<len(rows) or (want and not rows):
                raise ValueError('insufficient visits or missing language')
            stream=Random(f'full-pass-v1/{seed}/{b}/{lang}')
            count=want
            while count:
                first=[r.id for r in rows]
                rest=[r.id for r in rows for _ in range(ceil((r.supervised-1)/width)-1)]
                stream.shuffle(first)
                stream.shuffle(rest)
                sequence=(first+rest)[:count]
                visits[b].extend(sequence)
                count-=len(sequence)
            counts[b+'/'+lang]=dict(available_tiles=total,visits=want,answers=len(rows))
            remaining-=want
        assert remaining==0
    result=[]
    for b,items in visits.items():
        if len(items)%batch:
            raise ValueError('incomplete bucket batch')
        Random(f'answer-order-v1/{seed}/{b}').shuffle(items)
        blocks=[items[i:i+batch] for i in range(0,len(items),batch)]
        for i,block in enumerate(blocks):
            for j,key in enumerate(block):
                if key not in block[:j]:continue
                # Preserve the exact inventory without putting two windows of
                # the same answer into one gradient update.
                swap=next(((other,k) for other in blocks[i+1:]+blocks[:i] if key not in other
                          for k,value in enumerate(other) if value not in block),None)
                if swap is None:raise ValueError('not enough different answers in this bucket')
                other,k=swap
                block[j],other[k]=other[k],key
        result.extend(blocks)
    Random(f'update-order-v1/{seed}').shuffle(result)
    assert len(result)==steps and all(len(set(r))==batch for r in result)
    return result,counts


def assign(updates,by_id,sampler,width,bucket,save):
    plan=[]
    reached=set()
    distribution=Counter()
    distinct={}
    for step,batch in enumerate(updates,1):
        current=[]
        for key in batch:
            r=by_id[key]
            first=r.length-r.supervised
            loc=sampler.draw(key,first,r.supervised,width)
            assert loc==list(range(loc[0],loc[0]+width)) and first<=loc[0] and loc[-1]<r.length-1
            slots=sum(min(7,r.length-1-a) for a in loc)
            b=bucket(r.length)
            for a in loc:
                if (key,a) not in reached:
                    distribution[b+'/'+r.lang]+=1
                    reached.add((key,a))
            current.append(dict(id=key,lang=r.lang,bucket=b,input_tokens=r.length,prompt_tokens=first,
                    supervised_tokens=r.supervised,anchors=loc,slots=slots,prediction_slots=slots))
        assert len({v['bucket'] for v in current})==1
        plan.append(current)
        if step in save:
            distinct[str(step)]=dict(total=len(reached),by_group=dict(distribution))
    return plan,distinct
