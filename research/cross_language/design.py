"""Build balanced, fully authored diagnostic prompts without touching any evaluation pool."""
from pathlib import Path
import argparse, hashlib, json, random

HERE=Path(__file__).resolve().parent
LANG=('zh','en')
TASKS=('copy','rewrite','free')

def instruction(scenario, question, answer):
    ch='简体中文' if answer=='zh' else '英文'
    en='Simplified Chinese' if answer=='zh' else 'English'
    if scenario=='copy':
        return (f'下方有同一段材料的两个版本。仅逐字抄录{ch}版本，保留原有标点。不要加标题、引号或说明。'
                if question=='zh' else
                f'Two versions of the same passage appear below. Copy only the {en} version verbatim, preserving its punctuation. Add no title, quotation marks or explanation.')
    if scenario=='rewrite':
        return (f'请用{ch}把下面的材料改写成两句简明的报道。换一种说法，保留所有事实，不补充信息。只写正文，不加标题。'
                if question=='zh' else
                f'Rewrite the passage below as a brief two-sentence news report in {en}. Use different wording, preserve all the facts, and add no information. Give just the text without a headline.')
    return (f'请用{ch}为下面的场景续写一小段故事。用四句话写出接下来发生的事，加入一个具体的动作和一个意外的细节。只写续文，不加标题。'
            if question=='zh' else
            f'Continue the scene below with a short story in {en}. Write four sentences about what happens next. Include a concrete action and one unexpected detail. Give only the continuation, without a title.')

def make():
    raw=(HERE/'scenes.tsv').read_text().splitlines()
    assert len(raw)==48 and all(s.count('\t')==1 for s in raw)
    groups=[]
    for n,line in enumerate(raw,1):
        material=dict(zip(LANG,line.split('\t'),strict=True))
        for task in TASKS:
            for q in LANG:
                for a in LANG:
                    text=material[q]
                    if task=='copy':
                        order=LANG if n%2 else tuple(reversed(LANG))
                        text='\n\n'.join(material[l] for l in order)
                    prompt=instruction(task,q,a)+'\n\n'+text
                    groups.append(dict(id=f'diag-{n:02d}-{task}-{q}-{a}',scene=n,source='cross-language-v1',
                        scenario=task,input_lang=q,lang=a,prompt=prompt,expected=material[a] if task=='copy' else None))
    assert len(groups)==len({x['prompt'] for x in groups})==576
    random.Random(20261209).shuffle(groups)
    return groups

def write(dest,rows):
    encoded=''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in rows).encode()
    if dest.exists():assert dest.read_bytes()==encoded
    else:dest.write_bytes(encoded)
    print(dest,len(rows),hashlib.sha256(encoded).hexdigest())

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    rows=make()
    write(a.out/'main.jsonl',rows)
    # Prespecified independent repeat. Sixteen of 48 scenes, all four cells and both natural tasks.
    subset=[r for r in rows if r['scene']%3==1 and r['scenario']!='copy']
    random.Random(20261210).shuffle(subset)
    write(a.out/'repeat.jsonl',subset)
