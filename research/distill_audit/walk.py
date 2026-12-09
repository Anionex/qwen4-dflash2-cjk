"""Use the archived, seven-position validation implementation on every live prefix."""
from pathlib import Path
import time, torch
import validation_prefix as vp
import frozen as f

@torch.inference_mode()
def run():
    f.bindings=f.sha(f.BIND)
    records=[r for r,_,_,_ in f.specs('cross')]
    baseline=f.load(f.CROSS/'uniform.json')
    assert baseline['bindings_sha256']==f.bindings and baseline['chunk']==32
    assert baseline['replay_sha256']==f.sha(Path(vp.__file__))
    assert baseline['rows_sha256']==vp.digest(baseline['rows'])
    reference=[row for row in baseline['rows'] if row['scenario']!='copy']
    assert [r.id for r in records]==[x['id'] for x in reference]
    for i in range(f.load(f.CROSS/'summary.json')['rows']):
        witness=f.load(f.CROSS/'records'/f'{i:07d}.json')
        assert vp.digest(witness['data'])==witness['sha256']
        feat=witness['data']['feature']
        assert f.sha(f.CROSS/feat['index']['path'])==feat['sha256']
    model=f.materialize(f.BASE,f.BIND,'sdpa','cuda').eval().requires_grad_(False)
    for name in ['init','kl','dual','sharp','ce','mix']:
        start=time.monotonic()
        digest=f.locked(name)
        if name!='init':model.load_state_dict(f.from_serving(f.arm(name),backend='sdpa').state_dict(),strict=True)
        rows=[]
        for r in records:
            batch=f.to_device(f.cpu_batch([r]),'cuda')
            rows.append(vp.trace_row(model,r,batch,32))
        if name=='init':assert rows==reference
        f.atomic_json(f.OUT/f'walk-{name}.json',dict(rows=rows,rows_sha256=vp.digest(rows),
             script=f.sha(Path(__file__)),recipe=baseline['recipe'],sha256=digest,
             replay_sha256=baseline['replay_sha256'],seconds=time.monotonic()-start))
        print(name,len(rows),round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':run()
