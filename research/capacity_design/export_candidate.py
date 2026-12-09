"""Export only unmodified-width SpecForge candidates and verify every BF16 bit."""
from pathlib import Path
import argparse, tempfile, json, os, hashlib, re
import torch
from safetensors.torch import load_file
from specforge.export.to_sglang import export_to_sglang
from convert import verify,from_serving,sha
from common import ROOT,LOCK,atomic_json
from bench import locked_draft

D=Path('work/capacity-v1')
def digest(d):return hashlib.sha256(json.dumps(d,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def read(p):return json.loads(p.read_bytes())

def export(a):
    assert all(re.fullmatch('[A-Za-z][A-Za-z0-9_-]*',k) for k in (a.tag,a.alias))
    base=Path('models/incoai')
    assert sha(base/'model.safetensors')==locked_draft('incoai')[1]
    src=D/'factor'/a.tag
    protocol=read(src/'protocol.json')
    assert a.arm in protocol['arms'] and a.step in protocol['checkpoints']
    final=read(src/a.arm/'final.json')
    assert final['width']==6144 and final['identity']==digest(protocol)
    assert final['log']==sha(src/a.arm/'progress.jsonl')
    assert final['schedule']==digest(read(src/'schedule.json'))==protocol['schedule']['sha256']
    (snapshot,)=[s for s in final['checkpoints'] if s['step']==a.step]
    path=src/a.arm/f'step-{a.step:04}.safetensors'
    assert sha(path)==snapshot['sha256']
    metrics=read(src/'evaluation'/f'{a.arm}-{a.step}-dev.json')
    assert metrics['protocol']==digest(protocol) and metrics['checkpoint']==snapshot['sha256']
    assert digest(metrics['rows'])==metrics['sha256'] and metrics['cohort']=='dev'
    out=D/'exports'/a.alias
    out.parent.mkdir(exist_ok=True)
    provenance=dict(arm=a.arm,step=a.step,tag=a.tag,base=LOCK['incoai']['revision'],
        target=LOCK['teacher']['revision'],canonical=snapshot['sha256'],protocol=final['identity'],
        schedule=final['schedule'],validation=metrics['sha256'],driver=sha(Path(__file__)))
    m=from_serving(base)
    state=load_file(path)
    assert all(v.dtype==torch.bfloat16 and torch.isfinite(v).all() for v in state.values())
    m.load_state_dict(state,strict=True,assign=True)
    if out.exists():
        assert read(out/'origin.json')==provenance
        result=verify(base/'config.json',out/'serving',m)
        assert result==read(out/'roundtrip.json')
    else:
        with tempfile.TemporaryDirectory(dir=out.parent) as td:
            root=Path(td)
            stage=root/'publish'
            stage.mkdir()
            m.save_pretrained(root/'canonical')
            export_to_sglang(root/'canonical',stage/'serving')
            result=verify(base/'config.json',stage/'serving',m)
            atomic_json(stage/'origin.json',provenance)
            atomic_json(stage/'roundtrip.json',result)
            stage.rename(out)
    print(a.alias,json.dumps(result),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('tag')
    parser.add_argument('arm',choices=['A','B'])
    parser.add_argument('step',type=int)
    parser.add_argument('alias')
    export(parser.parse_args())
