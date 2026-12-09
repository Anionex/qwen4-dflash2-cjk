"""A locked evaluation-only 96-scene, two-task, two-input, two-output diagnostic."""
import hashlib,itertools,json,random,re,sys
from pathlib import Path
from collections import defaultdict,Counter

HERE=Path(__file__).resolve().parent
DIGEST='3fd525b62b9d30f592d1e2e3eac0f4f22064753d2996fe7551795fd51e4790d5'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def make():
    from design import instruction
    path=HERE/'scenes96.tsv'
    assert sha(path)==DIGEST
    rows=[]
    pairs=path.read_text().splitlines()
    assert len(pairs)==96 and all(p.count('\t')==1 for p in pairs)
    for i,line in enumerate(pairs,1):
        parts=dict(zip(('zh','en'),line.split('\t'),strict=True))
        for task,q,y in itertools.product(['rewrite','free'],['zh','en'],['zh','en']):
            prompt=instruction(task,q,y)+'\n\n'+parts[q]
            rows.append(dict(id=f'cap-{i:03d}-{task}-{q}-{y}',lang=y,input_lang=q,scene=i,
                       prompt=prompt,scenario=task,source='capacity-scenes-v2'))
    random.Random(2026120903).shuffle(rows)
    assert len({x['prompt'] for x in rows})==768
    return rows

def audit(root):
    # Detect overlapping source material, excluding the intentionally shared instructions.
    def grams(s):
        t=re.sub(r'\W+','',s.lower())
        return {t[i:i+12] for i in range(len(t)-11)}
    by=defaultdict(list)
    total=[]
    for i,line in enumerate((HERE/'scenes96.tsv').read_text().splitlines()):
        for text in line.split('\t'):
            v=grams(text)
            assert len(v)>12
            total.append(len(v))
            for w in v:by[w].append(len(total)-1)
    def check(s,ignore=None):
        c=Counter(j for x in grams(s) for j in by.get(x,()) if j!=ignore)
        return max([n/total[j] for j,n in c.items()]+[0.])
    maxima={}
    for split in ['train','train_medium','train_long','validation','validation_long','validation_public']:
        p=root/'data'/(split+'.jsonl')
        assert sha(p)==json.loads((root/'data/verified.json').read_text())['splits'][split]['sha256']
        maxima[split]=max(check(json.loads(line)['prompt']) for line in p.open())
    import design
    maxima['prior']=max(check(r['prompt']) for r in design.make())
    texts=[s for row in (HERE/'scenes96.tsv').read_text().splitlines() for s in row.split('\t')]
    maxima['internal']=max(check(t,j) for j,t in enumerate(texts))
    assert max(maxima.values())<.30,maxima
    return maxima

def install():
    import live_soft as soft
    import live_capture as live
    from block_parity import require
    soft.configure()
    live.SPLITS['capacity_diagnostic']=()
    def select(a,tok,context):
        require(a.split=='capacity_diagnostic' and a.ids is None and not a.limit,'only complete diagnostic runs')
        rows=make()
        require(list(live.read_rows(live.nonsealed(a.prompts)))==rows,'changed scene prompts')
        for row in rows:
            row['prompt_ids']=live.prompt_ids(tok,row['prompt'])
            require(len(row['prompt_ids'])+a.max_tokens+8<=context,'context exceeded')
        assert len(set(live.token_hash(r['prompt_ids']) for r in rows))==768
        return rows
    live.select_prompts=select
    pin=live.pin
    def add_pin(out,fields):
        import design
        return pin(out,dict(fields,design=sha(Path(design.__file__)),scenes=DIGEST,driver=sha(Path(__file__))))
    live.pin=add_pin
    live.main()

if __name__=='__main__':
    if sys.argv[1]=='prepare':
        sys.path.insert(0,str(HERE.parent/'cross_language'))
        root=HERE.parents[1]
        out=Path(sys.argv[2])
        rows=make()
        maxima=audit(root)
        out.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
        report=dict(scenes=DIGEST,prompts=sha(out),count=len(rows),max_fraction_shared_12grams=maxima)
        print(json.dumps(report,indent=2))
    else:install()
