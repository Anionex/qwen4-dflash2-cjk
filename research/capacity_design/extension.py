"""Select an additional disjoint short-prompt pool for longer teacher responses."""
import argparse
import hashlib
import json
from collections import defaultdict,Counter
from pathlib import Path

TRAIN = "c3485479c23cad71a6f04467e9cbc6e858f9892ba4a59bf51b2d515e2ee8c5da"
def main():
    p=argparse.ArgumentParser()
    p.add_argument("pool",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    assert hashlib.sha256(a.pool.read_bytes()).hexdigest()==TRAIN
    groups=defaultdict(list)
    for x in map(json.loads,a.pool.read_text().splitlines()):
        if 'prompt_tokens' not in x:groups[x['lang']].append(x)
    def key(r):return hashlib.sha256(('longer-answers/1/'+r['id']).encode()).digest()
    for g in groups.values():g.sort(key=key)
    records=[]
    for i in range(120):
        records.extend(sorted([groups[k].pop() for k in ['zh']*6+['ja','ko','en','code']],key=key))
    assert len({r['id'] for r in records})==1200
    blob=''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in records).encode()
    if a.out.exists():assert a.out.read_bytes()==blob
    else:
        with a.out.open('xb') as f:f.write(blob)
    print(hashlib.sha256(blob).hexdigest(),Counter(r['lang'] for r in records))
if __name__=='__main__':main()
