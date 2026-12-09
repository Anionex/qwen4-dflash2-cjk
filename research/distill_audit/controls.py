"""Cross-language fixed-stream controls at historical validation checkpoints."""
from pathlib import Path
import torch
import frozen as f
import validation_prefix as vp

CONTROLS={'CE400':'runs/C/step-000400','KL400':'kl/C/step-000400',
          'Greedy400':'refine/C/step-000400','Dual300':'dual/C/step-000300'}

@torch.inference_mode()
def run():
    refs=f.load(f.OUT/'walk-init.json')
    assert refs['sha256']==f.locked('init') and refs['replay_sha256']==f.sha(Path(vp.__file__))
    assert f.sha(f.BIND)==f.load(f.CROSS/'uniform.json')['bindings_sha256']
    records=[r for r,_,_,_ in f.specs('cross')]
    assert [r.id for r in records]==[r['id'] for r in refs['rows']]
    model=f.materialize(f.BASE,f.BIND,'sdpa','cuda').eval().requires_grad_(False)
    for tag,rel in CONTROLS.items():
        home=f.S/rel
        check=f.load(home/'roundtrip.json')
        folder=home/'serving'
        assert check['bitwise_equal'] and f.sha(folder/'model.safetensors')==check['export_sha256']
        model.load_state_dict(f.from_serving(folder,backend='sdpa').state_dict(),strict=True)
        rows=[vp.trace_row(model,r,f.to_device(f.cpu_batch([r]),'cuda'),32) for r in records]
        f.atomic_json(f.OUT/f'control-{tag}.json',dict(rows=rows,rows_sha256=vp.digest(rows),
             script=f.sha(Path(__file__)),recipe=refs['recipe'],sha256=check['export_sha256'],
             replay_sha256=refs['replay_sha256'],relative=rel))
        print(tag,len(rows),flush=True)
if __name__=='__main__':run()
