"""Stage a deterministic snapshot of completed, checksum-verified live receipts."""
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import argparse, json, os, hashlib
from safetensors import safe_open
import live_soft
import live_capture as live
from common import LOCK, atomic_json, token_hash
from convert import sha
from probe_bank import lexicon
from reserve_live import RESERVE
import experiment as e

FRESH='bd64168018b152bab957f8092f1fc349e0301428165b0d6052cdd45f86a73bad'
def verify_recipe(bank,split,prompt_digest):
    r=e.read(bank/'recipe.json')
    f=r['fields']
    assert r['sha256']==live.signature(f) and f['split']==split and f['prompts_sha256']==prompt_digest
    assert f['engine']['chunked_prefill_size']==-1 and f['engine']['context_length']==32768
    assert f['teacher']==LOCK['teacher']['revision'] and f['draft']['weights_sha256']==e.bench.locked_draft('incoai')[1]
    assert f['live_head']['writer']==sha(Path(live_soft.__file__)) and f['live_head']['head']['bindings_sha256']==e.BIND_SHA
    assert f['sampling']==dict(e.bench.params('greedy',192,natural=True),skip_special_tokens=False)
    return r

def features(bank,recipe,i,lex):
    rec=live.receipt(bank,i,recipe)
    qa=rec['qa']
    if not rec['feature']:return None
    d=rec['feature']['index'].copy()
    row=rec['response']
    assert d['recipe']==recipe['sha256'] and d['bindings_sha256']==e.BIND_SHA
    ids=row['prompt_ids']+row['output_ids'][:qa['kept']]
    assert token_hash(ids)==qa['input_sha256']==d['input_sha256']
    n=len(row['prompt_ids'])
    seq=ids[n:]
    earliest={}
    for j,t in enumerate(ids):earliest.setdefault(t,j)
    anchors=[]
    for step in qa['steps']:
        o=step['offset']
        if o+1>=len(seq):continue
        label=seq[o+1]
        assert seq[o]==step['path'][0]
        assert label==(step['path'][1] if step['accepted'] else step['bonus'])
        p=step['teacher_pmax'][0]
        novel=bool(lex[label]) and earliest[label]>n+o
        anchors.append([o,round(p,9),int(novel),step['accepted'],int(row['lang']=='zh' and
                   qa['response_lang']=='zh' and novel and p>=.90)])
    assert anchors and anchors[0][0]==0
    d.update(feature_sha256=rec['feature']['sha256'],prompt_sha256=qa['prompt_sha256'],
       response=qa['response_lang'],stream=qa['stream_lang'],flags=qa['signals'],visits=anchors,
       source=row['source'],ordinal=i)
    return d

def materialize(bank,d,dest):
    for key,h in [('path','feature_sha256'),('head_path','head_sha256')]:
        src=bank/d[key]
        assert src.parent==bank/'taps' and src.name.startswith(d['input_sha256']+'.') and sha(src)==d[h]
        dst=dest/d[key]
        if dst.exists():assert sha(dst)==d[h]
        else:os.link(src,dst)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--count',type=int,required=True)
    p.add_argument('--long',action='store_true')
    p.add_argument('--independent',action='store_true')
    opt=p.parse_args()
    live_soft.configure()
    lex=lexicon().tolist()
    train=e.D/'fresh01'
    valid=e.D/'valid01'
    dest=e.D/('stage'+str(opt.count)+('-all' if opt.long else ''))
    (dest/'taps').mkdir(exist_ok=True,parents=True)
    tr=verify_recipe(train,'train',FRESH)
    va=verify_recipe(valid,'reserve_validation',RESERVE)
    assert len(tr['fields']['plan'])==(600 if opt.independent else 2640) and len(va['fields']['plan'])==120
    tset,vset=[{tuple(x) for x in r['fields']['plan']} for r in (tr,va)]
    for j in (0,1):assert not {r[j] for r in tset}&{r[j] for r in vset}
    assert tr['fields']['engine']==va['fields']['engine']
    info={}
    for key,bank,recipe,n in [('valid',valid,va,120),('train',train,tr,opt.count)]:
        accepted=[]
        excluded=Counter()
        language=Counter()
        for i in range(n):
            d=features(bank,recipe,i,lex)
            if not d:excluded['short']+=1;continue
            language[d['lang']+'->'+d['response']]+=1
            if not opt.long and d['tokens']>4096:excluded['long']+=1;continue
            if key=='train':
                if d['response']!=d['lang']:excluded['language']+=1;continue
                if set(d['flags'])&{'short_cycle','cycle_at_end','repeated_span','fffd_interior','open_think'}:
                    excluded['response_quality']+=1;continue
                if len(d['visits'])<8:excluded['insufficient_anchors']+=1;continue
            materialize(bank,d,dest)
            accepted.append(d)
        idx=dest/(key+'.jsonl')
        body=''.join(json.dumps(d,ensure_ascii=False,separators=(',',':'))+'\n' for d in accepted)
        if idx.exists():assert idx.read_text()==body
        else:idx.write_text(body)
        info[key]=dict(hash=sha(idx),rows=len(accepted),excluded=excluded,raw_language=language,
            languages=Counter(d['lang'] for d in accepted),teacher_tokens=sum(d['assistant_tokens'] for d in accepted),
            anchors=sum(len(d['visits']) for d in accepted),focus=sum(a[4] for d in accepted for a in d['visits']),
            recipe=recipe['sha256'])
        print(key,info[key],flush=True)
    atomic_json(dest/'stage.json',dict(source=sha(Path(__file__)),teacher=LOCK['teacher']['revision'],
                count=opt.count,bindings=e.BIND_SHA,**info))
if __name__=='__main__':main()
