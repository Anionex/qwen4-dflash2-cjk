"""Inference-only decomposition of forward KL (soft) or reference NLL (cross)."""
import os, time
from pathlib import Path
import numpy as np
import torch
import frozen as f

def compare(b,a,teacher,y):
    b=b.float()
    a=a.float()
    u=b.log_softmax(-1)
    v=a.log_softmax(-1)
    if teacher is None:
        p=torch.zeros_like(u).scatter_(1,y[:,None],1.)
    else:
        p=teacher.float().softmax(-1)
    def avg(logp):return (logp*p).sum(-1)
    def ov(logp):return torch.minimum(p,logp.exp()).sum(-1)
    result=dict(gain=avg(v)-avg(u),peak0=u.amax(-1).exp(),peak1=v.amax(-1).exp(),
                entropy0=-(u.exp()*u).sum(-1),entropy1=-(v.exp()*v).sum(-1),
                overlap0=ov(u),overlap1=ov(v))
    for scale in [.8,.85,.9,.95]:
        w=(b*scale).log_softmax(-1)
        result['scale'+str(scale)]=avg(w)-avg(u)
        result['ov'+str(scale)]=ov(w)
    for rev in [False,True]:
        # Tie resolution by ascending or descending token ID. Sorting log-probabilities
        # preserves the original normalization. Only the association with token IDs changes.
        x,r=(u.flip(-1) if rev else u).sort(dim=-1,descending=True,stable=True)
        z,s=(v.flip(-1) if rev else v).sort(dim=-1,descending=True,stable=True)
        ref=p.flip(-1) if rev else p
        px=ref.gather(1,r)
        pz=ref.gather(1,s)
        shape0=(px*(z-x)).sum(-1)
        shape1=(pz*(z-x)).sum(-1)
        order0=((pz-px)*x).sum(-1)
        order1=((pz-px)*z).sum(-1)
        suffix='R' if rev else ''
        result['fixed_order'+suffix]=shape0
        result['fixed_shape'+suffix]=order0
        result['shape'+suffix]=(shape0+shape1)/2
        result['order'+suffix]=(order0+order1)/2
    return result

@torch.inference_mode()
def run():
    f.bindings=f.sha(f.BIND)
    paths=['init','kl']
    weights=[f.locked(k) for k in paths]
    models=[f.materialize(f.arm(k),f.BIND,'sdpa','cuda').eval().requires_grad_(False) for k in paths]
    for mode in ('cross','soft'):
        start=time.monotonic()
        manifest=f.load(f.OUT/(mode+'-init.json'))
        assert weights[0]==manifest['sha256'] and f.bindings==manifest['bindings']
        assert weights[1]==f.load(f.OUT/(mode+'-kl.json'))['sha256']
        seq=[]
        table=[]
        for i,(r,g,off,ref) in enumerate(f.specs(mode)):
            batch=f.to_device(f.cpu_batch([r]),'cuda')
            seq.append([r.id,r.lang,g,len(off)])
            for j in range(0,len(off),48):
                anchors=torch.tensor(off[j:j+48],device='cuda')+r.length-r.supervised
                local=dict(batch,anchors=anchors[None],anchor_keep=torch.ones_like(anchors[None],dtype=torch.bool))
                block=f.prepare_blocks(models[0].config.draft,local)
                def scores(m):
                    out=m(block.input_ids,batch['hidden_states'],block.layer_inputs,output_logits=False)
                    return m.compute_logits(out.hidden_states.reshape(len(anchors),8,-1)[:,1:2].contiguous())[:,0]
                target=models[0].lm_head(batch[f.HEAD_KEY][0,anchors]) if mode=='soft' else None
                d=compare(scores(models[0]),scores(models[1]),target,block.labels[0,:,1])
                table.append(torch.stack(list(d.values()),1).cpu().numpy())
            if i%250==0:print(mode,i,round(time.monotonic()-start,1),flush=True)
        assert seq==manifest['records']
        mat=np.concatenate(table)
        assert np.isfinite(mat).all()
        check=dict(zip(d,mat.T))
        for suffix in ['','R']:
            np.testing.assert_allclose(check['shape'+suffix]+check['order'+suffix],check['gain'],atol=3e-5)
        out=f.OUT/(mode+'-order')
        with out.with_suffix('.tmp').open('wb') as fh:np.savez_compressed(fh,values=mat)
        os.replace(out.with_suffix('.tmp'),out.with_suffix('.npz'))
        f.atomic_json(out.with_suffix('.json'),dict(keys=list(d),records=seq,mode=mode,
              data_sha256=f.sha(out.with_suffix('.npz')),weights=weights,bindings=f.bindings,
              script=f.sha(Path(__file__)),driver=f.sha(Path(f.__file__)),seconds=time.monotonic()-start))
        print(mode,'complete',mat.shape,flush=True)
if __name__=='__main__':run()
