"""Capture the native verification head inputs, aligned to the committed DFlash2 path.

The model, sampling logic and verification algorithm are unchanged. Only the
isolated capture process installs observers. No measurements here are timing data.
"""
from pathlib import Path
import torch
import torch.nn.functional as F
import live_capture as live
import soft_taps as soft
from common import LOCK, token_hash
from block_parity import require, cpu
from safetensors.torch import save_file
from safetensors import safe_open

BINDINGS=Path('work/bindings.safetensors')
BIND_SHA='86105f5ae1d542232444f42e3f45e75a705643c535207522b62461dca759a2db'

def scheduler_entry(root,cap,signature,*args,**kwargs):
    from sglang.srt.managers import scheduler
    from sglang.srt.layers.logits_processor import LogitsProcessor
    original=LogitsProcessor._get_logits
    heads={}
    def observe(self,hidden_states,lm_head,logits_metadata,*a,**kw):
        target_verify=logits_metadata.forward_mode.is_target_verify()
        if hidden_states.shape[-1]==soft.WIDTH and lm_head.weight.shape[0]>=soft.VOCAB:
            # One static tensor per graph shape. Graph replay performs this copy.
            # The draft uses its own candidate projection and never writes verify rows.
            x=hidden_states if target_verify else hidden_states[-1:]
            k='verify' if target_verify else 'extend'
            if k not in heads:
                heads[k]=torch.empty_like(x)
            require(x.shape==heads[k].shape and x.dtype==torch.bfloat16,'unexpected native head input')
            heads[k].copy_(x)
        return original(self,hidden_states,lm_head,logits_metadata,*a,**kw)
    LogitsProcessor._get_logits=observe
    loop=scheduler.Scheduler.run_event_loop
    def instrumented(instance):
        worker=instance.draft_worker
        weight=worker.target_worker.model_runner.model.lm_head.weight[:soft.VOCAB]
        require(weight.shape==(soft.VOCAB,soft.WIDTH) and weight.dtype==torch.bfloat16,'head layout changed')
        with safe_open(BINDINGS,framework='pt',device='cpu') as f:
            ref=f.get_tensor('lm_head')
            require(all(torch.equal(u.cpu().view(torch.int16),v.view(torch.int16))
                     for u,v in zip(weight.split(8192),ref.split(8192),strict=True)), 'native LM head mismatch')
        current={}
        base=live.LiveTrace
        class Recorded(base):
            def __init__(self,*a):
                super().__init__(*a)
                current.clear()
                current['trace']=self
                self.terminal=[]
                self.native=[]
            def record(self,kw,n,path=None):
                super().record(kw,n,path)
                if path is None:
                    x=heads['extend']
                    require(x.shape==(1,soft.WIDTH),'wrong prefill readout')
                    self.terminal.append(cpu(x))
                    self.native.append(F.linear(x,weight).float().argmax(-1).tolist())
                else:
                    x,stats=current.pop('block')
                    self.terminal.append(x[:n])
                    self.native.append(stats[:n])
            def save(self,emitted):
                a=live.alignment(self.generated[0],self.steps,emitted,self.cap)
                require(len(self.native)==1+len(self.steps) and self.native[0]==self.generated[:1],
                    'prefill projection disagrees with first committed token')
                for step,stats in zip(self.steps,self.native[1:],strict=True):
                    ids=step['path'][1:step['commit']]+[step['bonus']]
                    require([int(q[0]) for q in stats]==ids,'head argmax disagrees with verified path')
                    step['teacher_pmax']=[q[1] for q in stats]
                    step['teacher_gap']=[q[2] for q in stats]
                n=a['kept']
                if n>=2:
                    x=torch.cat(self.terminal,dim=0)[:n].contiguous()
                    require(x.shape==(n,soft.WIDTH) and torch.isfinite(x).all(),'invalid readouts')
                    key=token_hash(self.prompt+emitted[:n])
                    path=self.root.parent/'taps'/(key+'.head.safetensors')
                    meta=dict(input_sha256=key,teacher=LOCK['teacher']['revision'],recipe=self.recipe,
                        prompt_length=str(len(self.prompt)),positions=soft.POSITIONS,tensor_sha256=soft.tensor_sha(x))
                    tmp=self.root/(self.rid+'.head.tmp')
                    save_file({soft.TENSOR:x},tmp,metadata=meta)
                    if path.exists():path.rename(self.root/(self.rid+'.head.orphan'))
                    tmp.replace(path)
                super().save(emitted)
        live.LiveTrace=Recorded
        live.install(worker,root,cap,signature)
        accept=worker._accept_block
        def on_accept(*a,**kw):
            trace=current.get('trace')
            if trace is not None and not trace.done:
                require(kw['bs']==1 and 'block' not in current,'expected single verification')
                z=kw['next_token_logits'].reshape(8,-1).float()
                x=heads['verify']
                require(x.shape==(8,soft.WIDTH) and z.shape==(8,soft.VOCAB),'wrong verification layout')
                projected=F.linear(x,weight).float()
                if not torch.equal(z,projected):
                    raise ValueError(f'native verification head mismatch max={float((z-projected).abs().max())}, '
                                     f'argmax differences={int((z.argmax(-1)!=projected.argmax(-1)).sum())}')
                top=z.topk(2,dim=-1).values
                stats=torch.stack((z.argmax(-1).float(),z.softmax(-1).amax(-1),top[:,0]-top[:,1]),1)
                current['block']=(cpu(x),stats.tolist())
            return accept(*a,**kw)
        worker._accept_block=on_accept
        return loop(instance)
    scheduler.Scheduler.run_event_loop=instrumented
    return scheduler.run_scheduler_process(*args,**kwargs)

def configure():
    assert soft.sha(BINDINGS)==BIND_SHA
    ordinary_pin,ordinary_validate=live.pin,live.validate_feature
    def pin(out,fields):
        return ordinary_pin(out,dict(fields,live_head=dict(writer=soft.sha(Path(__file__)),
                    head=soft.recipe_fields(BINDINGS),reproject_verify='exact all eight rows, full vocabulary',
                    source='uncached prefill last row then native committed verification rows')))
    def validate(out,rec,*,finite=False):
        result=ordinary_validate(out,rec,finite=finite)
        if result is not None:
            d=result['index']
            d.update(soft.check_head(out/'taps',d['input_sha256'],d['prompt_tokens'],d['tokens'],d['recipe']))
            d['bindings_sha256']=BIND_SHA
            for step in rec['qa']['steps']:
                assert len(step['teacher_pmax'])==len(step['teacher_gap'])==step['commit']
        return result
    live.live_scheduler=scheduler_entry
    live.pin=pin
    live.validate_feature=validate

if __name__=='__main__':
    configure()
    live.main()
