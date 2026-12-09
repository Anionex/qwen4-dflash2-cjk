"""Rebuild the aligned, explicitly isolated FLORES-200 continuation diagnosis."""
import argparse, ast, collections, hashlib, json, tarfile, sys
from pathlib import Path
from urllib.request import urlopen

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from common import LOCK,read_rows,prompt_ids,tokenizer,token_hash
from prompts_filter import Dedup
from prompts_smoke import serialize

DATA='https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz'
ARCHIVE='b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6'
REV='ad9859b5cf7e2f5a96664ad1714443c7933c4639'
SCRIPT='b189ef9dcd4e35ead76d8abc3d306cb3258c9846d221cee5639e3ab569aab2cb'
CODE=f'https://raw.githubusercontent.com/ahlag/spec-decode-cjk/{REV}/accept.py'
PANELS={'primary':['en','zh-Hans'],'auxiliary':['zh-Hant','ja','ko']}
EXPECTED={'en':'eng_Latn','zh-Hans':'zho_Hans','zh-Hant':'zho_Hant','ja':'jpn_Jpan','ko':'kor_Hang'}

def sha(blob):return hashlib.sha256(blob).hexdigest()
def pin(path,blob):
    path.parent.mkdir(exist_ok=True,parents=True)
    if path.exists():
        if path.read_bytes()!=blob:raise ValueError('changed existing file at '+str(path))
    else:
        with path.open('xb') as out:out.write(blob)
def fetch(path,url,checksum):
    if not path.exists():
        with urlopen(url,timeout=90) as r:blob=r.read()
        if sha(blob)!=checksum:raise ValueError('unexpected upstream bytes')
        pin(path,blob)
    blob=path.read_bytes()
    if sha(blob)!=checksum:raise ValueError('source SHA-256 mismatch')
    return blob

def prompts(archive,script,tok):
    source=fetch(script,CODE,SCRIPT)
    node,=[t for t in ast.parse(source).body if isinstance(t,ast.Assign) and
                any(isinstance(q,ast.Name) and q.id=='LANGS' for q in t.targets)]
    names=ast.literal_eval(node.value)
    assert all(names[k][0]==v for k,v in EXPECTED.items())
    fetch(archive,DATA,ARCHIVE)
    by_lang={}
    inputs={}
    originals=[]
    with tarfile.open(archive,'r:gz') as f:
        def member(name):
            blob=f.extractfile('./flores200_dataset/'+name).read()
            inputs[name]=sha(blob)
            return blob.decode('utf-8').splitlines()
        meta=member('metadata_devtest.tsv')
        assert len(meta)==1013 and meta[0].startswith('URL\t')
        for lang,code in EXPECTED.items():
            sentences=member('devtest/'+code+'.devtest')
            assert len(sentences)==1012
            rows=[]
            for i,sentence in enumerate(sentences[:100],1):
                prompt=names[lang][1]+'\n\n'+sentence
                tokens=prompt_ids(tok,prompt)
                assert 0<len(tokens)<=4096-128 and sentence.strip()
                rows.append(dict(id=f'flores200-{i:04}-{code}',lang=lang,scenario='continuation',
                    benchmark='FLORES-200',suite='flores200-independent-diagnostic',
                    prompt=prompt,prompt_tokens=len(tokens),prompt_sha256=token_hash(tokens)))
                originals.append(sentence)
            by_lang[lang]=rows
    assert len({r['id'] for rows in by_lang.values() for r in rows})==500
    return by_lang,inputs,originals

def audit(inputs,pools,unreserved):
    registry=json.loads((ROOT/'evidence/continuation/inventory.json').read_text())['pools']
    receipt=json.loads((ROOT/'data/independent-acceptance.json').read_text())
    dedup=Dedup()
    for sentence in inputs:dedup.add(sentence,force=True)
    files={name:(pools/(name+'.jsonl'),registry[name]['sha256']) for name in ('prior','fresh','validation')}
    files['additional']=(unreserved,receipt['available_for_training']['sha256'])
    files['smoke']=(ROOT/'data/smoke.jsonl',json.loads((ROOT/'data/verified.json').read_bytes())['splits']['smoke']['sha256'])
    report={}
    for name,(p,expected) in files.items():
        assert sha(p.read_bytes())==expected
        overlaps=collections.Counter()
        n=0
        for row in read_rows(p):
            kind=dedup.add(row['prompt'],check_only=True)
            if kind:overlaps[kind]+=1
            n+=1
        report[name]=dict(n=n,digest=expected,overlap=dict(overlaps))
        if overlaps:raise ValueError(f'{name} overlaps: {overlaps}')
    return report

def build(a):
    tok=tokenizer(a.teacher)
    by_lang,sources,originals=prompts(a.archive,a.source,tok)
    inputs=audit(originals,a.pools,a.unreserved)
    record=dict(dataset=DATA,archive_sha256=ARCHIVE,member_sha256=sources,source=CODE,
        accept_sha256=SCRIPT,commit=REV,split='devtest',one_based_ids=[1,100],
        template='instruction + two newlines + decoded source line',languages=EXPECTED,
        teacher=LOCK['teacher']['revision'],reasoning_effort='off',enable_thinking=False,
        inventory_audit=inputs,panels={})
    for key,names in PANELS.items():
        rows=[by_lang[lang][i] for i in range(100) for lang in names]
        blob=serialize(rows)
        pin(a.out/(key+'.jsonl'),blob)
        record['panels'][key]=dict(rows=len(rows),languages=names,sha256=sha(blob),
           per_language={l:dict(prompt_tokens=sum(r['prompt_tokens'] for r in by_lang[l]),
               prompt_hashes=[r['prompt_sha256'] for r in by_lang[l]]) for l in names})
    payload=(json.dumps(record,ensure_ascii=False,indent=2,sort_keys=True)+'\n').encode()
    pin(a.out/'commitment.json',payload)
    if a.expected:assert a.expected.read_bytes()==payload
    print('source receipt',sha(payload),{k:p['sha256'] for k,p in record['panels'].items()})

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--archive',type=Path,default=ROOT/'.run/flores/flores200_dataset.tar.gz')
    p.add_argument('--source',type=Path,default=ROOT/'.run/flores/spec-decode-cjk/accept.py')
    p.add_argument('--teacher',type=Path,default=ROOT/'.run/models/teacher')
    p.add_argument('--out',type=Path,default=ROOT/'.run/flores/panel')
    p.add_argument('--pools',type=Path,default=ROOT/'.run/weights-only/prompts')
    p.add_argument('--unreserved',type=Path,default=ROOT/'.run/weights-only/acceptance-v2/training.jsonl')
    p.add_argument('--expected',type=Path)
    build(p.parse_args())
