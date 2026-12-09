"""Seal a separate 512-token live index. Preserve each receipt's original prefix."""
from collections import Counter
from pathlib import Path
import argparse
import json
import os
import stage
import experiment as e

MORE='306d8c0e58c8987457e573daf7e8ed3d526a3de172d9eaea191664c8ee263f19'

def verify():
    original=stage.verify_recipe(e.D/'fresh01','train',stage.FRESH)
    valid=stage.verify_recipe(e.D/'valid01','reserve_validation',stage.RESERVE)
    more=e.read(e.D/'more01/recipe.json')
    new=more['fields']
    assert more['sha256']==stage.live.signature(new)
    assert new['prompts_sha256']==MORE and len(new['plan'])==1200
    assert new['sampling']==dict(original['fields']['sampling'],max_new_tokens=512)
    assert new==dict(original['fields'],plan=new['plan'],prompts_sha256=MORE,sampling=new['sampling'])
    for col in (0,1):
        parts=[{r[col] for r in src['fields']['plan']} for src in (original,valid,more)]
        assert len(set.union(*parts))==2640+120+1200
    return original,valid,more

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--count',type=int,default=1200)
    args=parser.parse_args()
    assert 0 < args.count <= 1200 and args.count%10==0
    stage.live_soft.configure()
    original,valid,more=verify()
    bank=e.D/'more01'
    out=e.D/f'answers{args.count}'
    (out/'taps').mkdir(exist_ok=True,parents=True)
    old=e.D/'stage2400'
    parent=e.read(old/'stage.json')
    assert parent['valid']['recipe']==valid['sha256'] and parent['train']['recipe']==original['sha256']
    assert e.sha(old/'valid.jsonl')==parent['valid']['hash']
    for d in map(json.loads,(old/'valid.jsonl').read_text().splitlines()):
        stage.materialize(old,d,out)
    if not (out/'valid.jsonl').exists():os.link(old/'valid.jsonl',out/'valid.jsonl')
    assert e.sha(out/'valid.jsonl')==parent['valid']['hash']
    lex=stage.lexicon().tolist()
    rows=[]
    language,excluded=Counter(),Counter()
    for i in range(args.count):
        d=stage.features(bank,more,i,lex)
        if not d:excluded['short']+=1;continue
        language[d['lang']+'->'+d['response']]+=1
        if d['tokens']>4096:excluded['long']+=1;continue
        if d['response']!=d['lang']:excluded['language']+=1;continue
        if set(d['flags'])&{'short_cycle','cycle_at_end','repeated_span','fffd_interior','open_think'}:
            excluded['response_quality']+=1;continue
        if len(d['visits'])<8:excluded['insufficient_anchors']+=1;continue
        stage.materialize(bank,d,out)
        rows.append(d)
    assert len(rows)+sum(excluded.values())==args.count
    index=out/'train.jsonl'
    body=''.join(json.dumps(d,ensure_ascii=False,separators=(',',':'))+'\n' for d in rows)
    if index.exists():assert index.read_text()==body
    else:index.write_text(body)
    tr=dict(hash=e.sha(index),rows=len(rows),excluded=excluded,raw_language=language,
            languages=Counter(d['lang'] for d in rows),teacher_tokens=sum(d['assistant_tokens'] for d in rows),
            anchors=sum(len(d['visits']) for d in rows),focus=sum(a[4] for d in rows for a in d['visits']),
            recipe=more['sha256'])
    spec=dict(source=e.sha(Path(__file__)),writer=e.sha(Path(stage.__file__)),teacher=parent['teacher'],
              bindings=parent['bindings'],count=args.count,train=tr,valid=parent['valid'])
    if (out/'stage.json').exists():assert e.read(out/'stage.json')==spec
    else:e.atomic_json(out/'stage.json',spec)
    print('complete',out,tr,flush=True)

if __name__=='__main__':main()
