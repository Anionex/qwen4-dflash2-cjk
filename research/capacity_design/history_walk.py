"""Apply one frozen first-slot readout at every legal prefix. Diagnostic only."""
from pathlib import Path
import argparse
from unittest.mock import patch
import torch
from safetensors.torch import load_file
import experiment as e
from factor_data import Bank,digest
from factor_eval import assess,restore
from history_fit import normalize
from probe_bank import lexicon
from specforge.algorithms.objectives.inputs import prepare_blocks


def corrected(h,raw,coeff,alpha):
    x=h[:,1].float()
    z=torch.cat([normalize(x)-coeff['x'],normalize(raw)-coeff['z']],1)
    delta=z@coeff['w']+coeff['y']
    out=h.clone()
    out[:,1]=(x+alpha*x.square().mean(-1,keepdim=True).sqrt()*delta).to(h.dtype)
    return out


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--fit',type=Path,required=True)
    p.add_argument('--only',choices=['base','B-4800'])
    a=p.parse_args()
    a.out.mkdir(exist_ok=True)
    root=e.D/'factor/coverage6400-03'
    spec=e.read(root/'protocol.json')
    meta=e.read(a.fit/'fit.json')
    assert meta['writer']==e.sha(Path(__file__).with_name('history_coefficients.py'))
    assert meta['params']==e.sha(a.fit/'linear.safetensors') and meta['key']=='draft_plus_layer_35'
    original=e.forward
    coef=load_file(a.fit/'linear.safetensors',device='cuda')
    bank=Bank(e.D/spec['bank'])
    assert spec['bank_receipt']==bank.meta
    receipt=e.D/'history-bank01/receipt.json'
    assert meta['receipt']==e.sha(receipt)
    proof=e.read(receipt)
    assert proof['bank']==bank.meta
    assert {r['id'] for r in proof['index'] if r['part']!=2}.isdisjoint(bank.dev)
    alpha=meta['alpha']
    assert alpha==.25
    def forward(m,b,block):
        visible={k:v for k,v in b.items() if k!=e.HEAD_KEY}
        h=original(m,visible,block)
        assert len(block.anchors)==1
        ax=block.anchors.flatten()
        return corrected(h,visible['hidden_states'][0,ax-1,-2048:],coef,alpha)
    lex=lexicon().tolist()
    for tag,step in [('base',0),('B-4800',4800)]:
        if a.only and tag!=a.only:continue
        out=a.out/(tag+'.json')
        assert not out.exists()
        ref=e.read(root/'evaluation'/(tag+'-dev.json'))
        assert ref['sha256']==digest(ref['rows']) and ref['protocol']==digest(spec)
        if step:
            m,s=restore(root,'B',step,spec)
            assert s['sha256']==ref['checkpoint']
        else:
            m=e.model_base()
            assert proof['model']==ref['checkpoint']
        for k in (bank.dev[0],bank.dev[-1]):
            rec=bank.records[k]
            b=e.to_device(e.cpu_batch([rec]),'cuda')
            ax=rec.length-rec.supervised+1
            j=torch.tensor([[ax]],device='cuda')
            block=prepare_blocks(m.config.draft,dict(b,anchors=j,anchor_keep=j>=0))
            before=forward(m,b,block)
            raw=original(m,b,block)
            assert torch.equal(raw[:,2:],before[:,2:]) and torch.equal(raw[:,0],before[:,0])
            assert not torch.equal(raw[:,1],before[:,1])
            b['hidden_states'][:,ax:].neg_()
            assert torch.equal(before,forward(m,b,block))
        details=dict(fit=e.sha(a.fit/'fit.json'),checkpoint=ref['checkpoint'],cohort='dev',
                     reference=ref['sha256'],intervention=e.sha(Path(__file__)),alpha=alpha,
                     no_future=True,changed_slots=[1],diagnostic_only=True)
        with patch.object(e,'forward',forward):
            report=assess(m,bank,bank.dev,lex,out,details)
        print(tag,ref['summary']['actual-zh'],report['summary']['actual-zh'],flush=True)
        del m
        torch.cuda.empty_cache()
    print('complete',flush=True)


if __name__=='__main__':main()
