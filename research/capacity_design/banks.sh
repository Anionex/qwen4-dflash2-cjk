#!/bin/bash
set -eo pipefail
d=work/capacity-v1
python - "$d" <<'PY'
from pathlib import Path
from collections import defaultdict,Counter
import hashlib,sys,json
d=Path(sys.argv[1])
base=Path('work/continuation/prompts')
assert hashlib.sha256((base/'fresh.jsonl').read_bytes()).hexdigest()=='468229dd53a16c01a7b5aa563323fd4e4cc9932090d4748647ca519a1b941bc2'
rows=[json.loads(s) for s in (base/'fresh.jsonl').read_text().splitlines()]
dev=[json.loads(s) for s in (base/'new_validation.jsonl').read_text().splitlines()]
assert len(rows)==2640 and len(dev)==120 and len(set(x['id'] for x in rows+dev))==2760
g=defaultdict(list)
for r in rows:g['prompt_tokens' in r,r['lang']].append(r)
def key(x):return hashlib.sha256(('live-bank-v1:'+x['id']).encode()).hexdigest()
for part in g.values():part.sort(key=key)
order=[]
for long,n in [(False,240),(True,24)]:
    for i in range(n):
        group=[g[long,l].pop() for l in ['zh']*6+['ja','ko','en','code']]
        order.extend(sorted(group,key=key))
assert not any(g.values()) and len(order)==2640
p=d/'inputs'/'fresh_ordered.jsonl'
text=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in order)
if p.exists():assert p.read_text()==text
else:p.write_text(text)
print('prompt hash',hashlib.sha256(p.read_bytes()).hexdigest(),flush=True)
PY
python -u "$d/src/reserve_live.py" capture --server "$d/servers/incoai.json" --prompts "work/continuation/prompts/new_validation.jsonl" --split reserve_validation --out "$d/valid01" --max-tokens 192 --limit 120 --timeout 240
python -u "$d/src/reserve_live.py" verify --out "$d/valid01"
python -u "$d/src/live_soft.py" capture --server "$d/servers/incoai.json" --prompts "$d/inputs/fresh_ordered.jsonl" --split train --out "$d/fresh01" --max-tokens 192 --limit 2640 --timeout 240
python -u "$d/src/live_soft.py" verify --out "$d/fresh01"
