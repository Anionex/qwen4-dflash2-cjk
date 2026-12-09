"""Release prompt-free trial ledgers, verify every entry and unpack without overwrites."""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
import numpy as np
from analyze_micro import ROOT,DEST,sha,read

PRIVATE=ROOT/'.run/analysis/capacity-v1'
RELEASE=DEST/'records'
ALLOWED=re.compile(r'(?:a/cross-results/(?:layout\.json|(?:base|paired600-s\d+-[ABCD])\.(?:npz|json))|'
    r'a/cross-final01/(?:complete\.json|(?:incoai|original|Context1600|Tiled9600)\.(?:npz|json))|'
    r'c/shared-updates01/(?:protocol|tile_control|middle|common|agreement|common_150|tile_150|other_delta)\.json|'
    r'[ac]/factor/[a-z0-9A-Z_-]+/(?:protocol\.json|schedule\.json|[ABCD]/(?:final\.json|progress\.jsonl)|'
    r'evaluation/(?:[ABCD]-\d+|base|original)-(?:training|dev)\.json))')
SENSITIVE=re.compile(rb'(?:/Users/|/root/|\b(?:hf|ghp)_[0-9a-zA-Z]{20,}|"(?:prompt|messages|text|output_ids|input_ids|token_ids|labels|authorization|cookie)"\s*:)')
def digest(blob):return hashlib.sha256(blob).hexdigest()
def validate(key,blob):
    assert ALLOWED.fullmatch(key) and '..' not in PurePosixPath(key).parts,key
    if key.endswith('.npz'):
        with np.load(io.BytesIO(blob),allow_pickle=False) as f:
            assert f.files==['values'] and f['values'].shape==(31904,8) and np.isfinite(f['values']).all()
    else:
        assert not SENSITIVE.search(blob),key
        if key.endswith('.jsonl'):
            for row in blob.splitlines():json.loads(row)
        else:json.loads(blob)

def inputs(group,names):
    files=[]
    if group=='capacity':
        files.extend((PRIVATE/'a/cross-results').glob('*'))
        names=[f'a/paired600-s{i}' for i in [719,2026,3457,9323,16843]]+names
    if group=='transfer':
        files.extend((PRIVATE/'a/cross-final01').glob('*'))
        files.extend((PRIVATE/'c/shared-updates01').glob('*.json'))
        assert len(files)==17
    for name in names:
        host,tag=name.split('/')
        assert host in ('a','c') and re.fullmatch('[a-z0-9A-Z_-]+',tag)
        src=PRIVATE/host/'factor'/tag
        proof=read(src/'protocol.json')
        assert proof['tag']==tag
        files.extend([src/'protocol.json',src/'schedule.json'])
        for arm in proof['arms']:
            assert re.fullmatch('[ABCD]',arm)
            log=src/arm/'progress.jsonl'
            final=src/arm/'final.json'
            assert read(final)['log']==sha(log)
            files.extend([log,final])
        files.extend((src/'evaluation').glob('*.json'))
    assert files and len(set(files))==len(files)
    return sorted(files)

def pack(group,names):
    RELEASE.mkdir(parents=True,exist_ok=True)
    path=RELEASE/(group+'.zip')
    parts={}
    output=io.BytesIO()
    with ZipFile(output,'w') as arc:
        for f in inputs(group,names):
            key=f.relative_to(PRIVATE).as_posix()
            blob=f.read_bytes()
            validate(key,blob)
            parts[key]=digest(blob)
            arc.writestr(ZipInfo(key),blob,compress_type=ZIP_DEFLATED,compresslevel=7)
    binary=output.getvalue()
    doc=dict(sha256=digest(binary),entries=parts)
    if path.exists():assert path.read_bytes()==binary and read(path.with_suffix('.json'))==doc
    else:
        with path.open('xb') as f:f.write(binary)
        with path.with_suffix('.json').open('x') as f:print(json.dumps(doc,indent=2),file=f)
    return path

def check(path,dest=None):
    data=read(path.with_suffix('.json'))
    assert sha(path)==data['sha256']
    with ZipFile(path) as archive:
        assert archive.namelist()==list(data['entries'])
        for key,checksum in data['entries'].items():
            blob=archive.read(key)
            assert digest(blob)==checksum
            validate(key,blob)
            if dest:
                f=dest/key
                assert f.resolve().is_relative_to(dest.resolve())
                f.parent.mkdir(exist_ok=True,parents=True)
                if f.exists():assert sha(f)==checksum,f
                else:
                    with f.open('xb') as w:w.write(blob)
                assert sha(f)==checksum
    print(path.name,len(data['entries']),path.stat().st_size,data['sha256'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('pack','check','unpack'))
    p.add_argument('group',nargs='?')
    p.add_argument('runs',nargs='*')
    p.add_argument('--dest',type=Path,default=PRIVATE)
    args=p.parse_args()
    if args.group:assert re.fullmatch('[A-Za-z0-9_-]+',args.group)
    if args.action=='pack':
        assert args.group
        check(pack(args.group,args.runs))
    else:
        assert not args.runs
        files=[RELEASE/(args.group+'.zip')] if args.group else sorted(RELEASE.glob('*.zip'))
        assert files
        for file in files:check(file,args.dest if args.action=='unpack' else None)
