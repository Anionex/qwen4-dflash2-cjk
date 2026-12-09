"""Reproduce logged *pre-update* values without gradients or an optimizer."""
from pathlib import Path
from types import SimpleNamespace
import torch
import frozen as f
from train import runtime_for
from train_schedule import batches
import train

@torch.inference_mode()
def run():
    bindings=f.sha(f.BIND)
    assert f.sha(Path(train.__file__))=='e4b92d76a369539bf59e2ec48d26350752148f8ac1b61f5c7f1ef9364f98c0b5'
    index=f.S/'indices/C.jsonl'
    bank={r.id:r for r in f.index_records(index,f.draft_config(),soft=True,bindings_sha256=bindings)}
    schedule=f.load(f.S/'kl/C/schedule.json')
    model=f.materialize(f.BASE,f.BIND,'sdpa','cuda').eval().requires_grad_(False)
    results=[]
    for tag,folder in f.ARMS.items():
        home=f.S/folder/'C'
        run=f.load(home/'run.json')
        assert f.sha(index)==run['sha256']['train'] and bindings==run['sha256']['bindings']
        assert run['sha256']['init']==f.locked('init')
        progress={r['step']:r for r in f.read_rows(home/'progress.jsonl') if r['event']=='train'}
        opts=SimpleNamespace(**run['options'])
        runtime=runtime_for(model,opts).eval().requires_grad_(False)
        assert not torch.is_grad_enabled() and not any(p.requires_grad for p in runtime.parameters())
        for step in [1,101,201,301,401]:
            path=home/f'step-{step-1:06d}'
            if step>1 and not (path/'serving/model.safetensors').exists():continue
            ckpt=f.BASE if step==1 else path/'serving'
            if step>1:assert f.load(path/'roundtrip.json')['export_sha256']==f.sha(ckpt/'model.safetensors')
            model.load_state_dict(f.from_serving(ckpt,backend='sdpa').state_dict(),strict=True)
            visits=schedule[step-1]
            assert progress[step]['examples']==[v['id'] for v in visits]
            num=den=hits=chains=0
            for part in batches(visits,opts):
                b=f.cpu_batch([bank[r['id']] for r in part])
                if tag=='ce':del b[f.HEAD_KEY]
                width=max(len(v['anchors']) for v in part)
                positions=torch.zeros((len(part),width),dtype=torch.long)
                mask=torch.zeros_like(positions,dtype=torch.bool)
                for i,v in enumerate(part):
                    n=len(v['anchors'])
                    positions[i,:n]=torch.tensor(v['anchors'])
                    mask[i,:n]=True
                b.update(anchors=positions,anchor_keep=mask)
                result=runtime(f.to_device(b,'cuda'),step=step-1,total_steps=opts.steps,collect_detailed_metrics=False)
                num+=result.numerator
                den+=result.denominator
                h,c=result.ratios['accepted_draft_tokens']
                hits+=h
                chains+=c
            row=dict(tag=tag,step=step,rows=len(visits),anchors=int(chains),denominator=float(den),
                    logged=progress[step]['loss'],computed=float(num/den),
                    prefix=1+float(hits/chains),logged_prefix=progress[step]['sampled_prefix_proxy'])
            assert row['anchors']==progress[step]['anchors']
            results.append(row)
            print(row,flush=True)
            f.atomic_json(f.OUT/'loss-check.json',dict(script=f.sha(Path(__file__)),train=f.sha(Path(train.__file__)),rows=results))
if __name__=='__main__':run()
