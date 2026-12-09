"""Export the matched RadixArk run with the correct initialization in its provenance."""
import argparse
from pathlib import Path
import tempfile
import torch
from safetensors.torch import load_file
from export_candidate import D,LOCK,atomic_json,digest,export_to_sglang,from_serving,locked_draft,read,sha,verify


def main():
    p=argparse.ArgumentParser()
    p.add_argument('step',type=int)
    step=p.parse_args().step
    tag='full9600-radix'
    src=D/'factor'/tag
    base=Path('models/original')
    protocol=read(src/'protocol.json')
    assert protocol['tag']==tag and protocol['initialization']=='original'
    assert protocol['initial_revision']==LOCK['original']['revision']
    assert protocol['initial_weights']==locked_draft('original')[1]==sha(base/'model.safetensors')
    assert protocol['code']['original_full.py']==sha(Path(__file__).with_name('original_full.py'))
    final=read(src/'B/final.json')
    assert final['identity']==digest(protocol) and final['width']==6144 and final['arm']=='B'
    assert final['log']==sha(src/'B/progress.jsonl')
    assert final['schedule']==digest(read(src/'schedule.json'))==protocol['schedule']['sha256']
    choices=[]
    for rec in final['checkpoints']:
        s=rec['step']
        assert s in protocol['checkpoints']
        v=read(src/f'evaluation/B-{s}-dev.json')
        assert v['protocol']==final['identity'] and v['checkpoint']==rec['sha256']
        assert v['cohort']=='dev' and v['independent_walk'] and v['sha256']==digest(v['rows'])
        assert v['driver']==sha(Path(__file__).with_name('factor_eval.py'))
        rows=[r for r in v['rows'] if r['response']=='zh']
        assert len(rows)==69
        choices.append((sum(r['counts']['checks'] for r in rows),s,rec['sha256'],v['sha256']))
    assert sorted(v[1] for v in choices)==protocol['checkpoints']
    checks,s,expected,trace=min(choices)
    assert step==s and checks<5346
    path=src/f'B/step-{step:04}.safetensors'
    assert sha(path)==expected
    proof=dict(arm='B',step=step,tag=tag,base=protocol['initial_revision'],target=LOCK['teacher']['revision'],
               canonical=expected,protocol=final['identity'],schedule=final['schedule'],
               validation=trace,driver=sha(Path(__file__)))
    m=from_serving(base)
    state=load_file(path)
    assert all(w.dtype==torch.bfloat16 and torch.isfinite(w).all() for w in state.values())
    m.load_state_dict(state,strict=True,assign=True)
    out=D/'exports/RadixLong'
    out.parent.mkdir(exist_ok=True,parents=True)
    if not out.exists():
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            home=Path(tmp)
            m.save_pretrained(home/'canonical')
            dest=home/'checked'
            dest.mkdir()
            export_to_sglang(home/'canonical',dest/'serving')
            result=verify(base/'config.json',dest/'serving',m)
            atomic_json(dest/'origin.json',proof)
            atomic_json(dest/'roundtrip.json',result)
            dest.rename(out)
    assert read(out/'origin.json')==proof
    assert read(out/'roundtrip.json')==verify(base/'config.json',out/'serving',m)
    print('complete',read(out/'roundtrip.json'),flush=True)


if __name__=='__main__':main()
