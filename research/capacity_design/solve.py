"""Construct finite-set witnesses using the existing final down projection."""
from pathlib import Path
import sys,time
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
import experiment as e

def checked():
    meta=e.read(e.OUT/'capture.json')
    path=e.OUT/'bank.safetensors'
    assert e.sha(path)==meta['archive'] and meta['data']==e.PLAN_SHA
    assert e.sha(Path(e.__file__))==meta['script']
    b=load_file(path,device='cuda')
    m=e.model_base()
    assert torch.equal(b['w'],m.backbone.layers[-1].mlp.down_proj.weight)
    assert torch.equal(b['gamma'],m.backbone.final_norm.weight)
    return b,m

def design(b,n):
    u=b['u'][:n,:2].double().flatten(0,1)
    scale=u.norm(dim=1,keepdim=True)
    a=u/scale
    gram=a@a.T
    ev=np.linalg.eigvalsh(gram.cpu().numpy())
    s=np.sqrt(np.maximum(ev,0))
    stats=dict(rows=len(a),cols=a.shape[1],rank=int((s>1e-7).sum()),smallest=float(s[0]),
               largest=float(s[-1]),condition=float(s[-1]/s[0]) if s[0]>0 else None,
               c0_min=float(b['c'][:n,0].abs().min()),joint_min=float(b['c'][:n].float().norm(dim=1).min()))
    if stats['rank']==len(a):
        proj=torch.cholesky_solve(a,torch.linalg.cholesky(gram))
    else:
        proj=torch.linalg.pinv(gram,rtol=1e-12,hermitian=True)@a
    return u,proj/scale,stats

def residual(b,w,n):
    raw=b['u'][:n,:2].double()@w.double().T
    return b['b'][:n,1].double()+(b['c'][:n].double()*raw.flip(1)).sum(1)

def interpolate(b,n,design,target):
    u,p,_=design
    w=b['w'].double()
    r=residual(b,w,n)
    c=b['c'][:n].double().flip(1)
    # For every example, share the pre-norm correction between both convolution taps.
    increments=(target-r)[:,None]*c/c.square().sum(1,keepdim=True).clamp_min(1.e-15)
    delta=increments.flatten(0,1).T@p
    next_w=w+delta
    source_diff=(residual(b,next_w,n)-target)
    audit=dict(relative_w=float(delta.norm()/w.norm()),
               relative_r=float(source_diff.norm()/target.norm()),
               max_residual=float(source_diff.abs().max()),
               max_increment=float(delta.abs().max()),bf16_changed=float((next_w.bfloat16()!=b['w']).float().mean()))
    return next_w,audit

def teacher_target(b,n):
    r=residual(b,b['w'],n)
    v=b['teacher'][:n].double()/b['gamma'].double()
    v=v/v.norm(dim=-1,keepdim=True)*r.norm(dim=-1,keepdim=True)
    v[2::3]=r[2::3]
    return v

def rerun(m,b,w,indices=None,check=False):
    if indices is None:indices=torch.arange(len(b['u']),device='cuda')
    assert w.dtype==torch.bfloat16
    layer=m.backbone.layers[-1]
    stats=[]
    for idx in indices.split(3):
        v=F.linear(b['u'][idx].reshape(1,-1,6144),w).reshape(-1,8,2048)
        r=b['b'][idx]+layer.mlp_conv.finish(v.reshape(1,-1,2048),b['coeff'][idx].reshape(1,-1,2,128)).reshape_as(v)
        h=m.backbone.final_norm(r)
        if check:
            assert torch.equal(v,b['v'][idx]) and torch.equal(h,b['h'][idx]),(idx.tolist(),float((v-b['v'][idx]).abs().max()),float((h-b['h'][idx]).abs().max()))
        stat,path=e.scoring(m,h,b['prev'][idx],b['target'][idx],b['teacher'][idx])
        stat['accepted']=((path==b['labels'][idx])&b['mask'][idx]).long().cumprod(1).sum(1)
        stat['target']=b['target'][idx]
        stats.append(stat)
    return e.join(stats)

def full(m,b,w,rows,index,n,fast):
    module=m.backbone.layers[-1].mlp.down_proj
    module.weight.copy_(w)
    assert torch.equal(module.weight,w)
    vals=[]
    for row in rows[:n//3]+rows[192:]:
        batch,blocks,anchors,teacher,t=e.packed(m,index[row['id']],row)
        _,v=e.record(m,row,batch,blocks,anchors,teacher,t)
        vals.append(v)
    module.weight.copy_(b['w'])
    result=e.join(vals)
    idx=torch.cat((torch.arange(n),torch.arange(576,864))).to('cuda')
    deviations={k:int((result[k]!=v[idx]).sum()) for k,v in fast.items() if k in ('raw','hit','covered','first','pick','rank')}
    merged={k:v.clone() for k,v in fast.items()}
    for k in merged:merged[k][idx]=result[k]
    return merged,deviations

def transfer(metrics,ref,n):
    outputs={}
    for name,idx in [('fit',torch.arange(n)),('dev',torch.arange(576,864))]:
        idx=idx.cuda()
        kind=idx%3
        mask_set={'all':torch.ones_like(idx,dtype=torch.bool),'out':kind==0,'in':kind==1,'keep':kind==2,
                  'joint_out':(kind==0)&~ref['covered'][idx],
                  'joint_in':(kind==1)&ref['covered'][idx]&~ref['hit'][idx],
                  'joint_keep':(kind==2)&ref['hit'][idx]}
        outputs[name]={}
        for k,mask in mask_set.items():
            j=idx[mask]
            a=ref['hit'][j]
            z=metrics['hit'][j]
            outputs[name][k]=dict(n=len(j),initial=int(a.sum()),final=int(z.sum()),
                gains=int((~a&z).sum()),losses=int((a&~z).sum()),raw=int(metrics['raw'][j].sum()),
                covered=int(metrics['covered'][j].sum()))
    return outputs

def print_row(tag,doc):
    parts=[]
    for split in ('fit','dev'):
        t=doc['transfer'][split]
        parts.append([split,t['out']['covered'],t['out']['raw'],t['out']['final'],t['in']['final'],t['keep']['losses']])
    print(tag,*parts,'relative',round(doc['solve']['relative_w'],6),'replay',doc.get('deviations'),flush=True)

def commit(tag,b,m,n,w,audit,meta,rows,index,full_eval=True):
    work=e.OUT/tag
    work.mkdir(exist_ok=True)
    dst=work/'down.safetensors'
    e.save(dst,{'weight':w.bfloat16()})
    reload=load_file(dst,device='cuda')['weight']
    assert torch.equal(reload,w.bfloat16())
    metrics=rerun(m,b,reload)
    deviations=None
    if full_eval:metrics,deviations=full(m,b,reload,rows,index,n,metrics)
    ref=load_file(e.OUT/'initial.safetensors',device='cuda')
    e.write_metrics(work/'metrics.safetensors',metrics)
    doc=dict(tag=tag,n=n,script=e.sha(Path(__file__)),time=time.time(),weight=e.sha(dst),
             data=e.PLAN_SHA,metrics=e.sha(work/'metrics.safetensors'),solve=audit,
             meta=meta,full=full_eval,deviations=deviations,
             groups=e.summary(metrics,n),transfer=transfer(metrics,ref,n))
    e.atomic_json(work/'result.json',doc)
    print_row(tag,doc)
    return doc

@torch.inference_mode()
def main():
    b,m=checked()
    rows,index=e.bank()
    ref=rerun(m,b,b['w'],check=True)
    original=load_file(e.OUT/'initial.safetensors',device='cuda')
    print('fast parity',{k:int((v!=original[k]).sum()) for k,v in ref.items() if k in ['raw','hit','covered']},flush=True)
    for n in [36,144,576]:
        start=time.monotonic()
        form=design(b,n)
        print('rank',n,form[2],flush=True)
        target=teacher_target(b,n)
        w,audit=interpolate(b,n,form,target)
        print('reconstruction',n,audit,flush=True)
        commit(f'teacher-{n}',b,m,n,w,audit,dict(design=form[2],method='teacher direction'),rows,index)
        print('seconds',round(time.monotonic()-start,2),flush=True)

if __name__=='__main__':main()
