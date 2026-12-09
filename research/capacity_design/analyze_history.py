"""Pair CPU first decisions by whole validation answer and audit GPU agreement."""
from pathlib import Path
import numpy as np
from analyze_factor import D,digest
from analyze_micro import HERE,DEST,read,sha,write


def metrics(a,b,labels,draws):
    size=np.bincount(labels)
    out={}
    for j,k in enumerate(('selected','unary','covered')):
        before,after=a[:,j],b[:,j]
        diff=after.astype(int)-before
        delta=np.bincount(labels,weights=diff)
        assert int(delta.sum())==int(after.sum())-int(before.sum())
        ci=np.quantile(100*(draws@delta)/(draws@size),[.025,.975])
        out[k]=dict(before=int(before.sum()),after=int(after.sum()),gains=int((diff>0).sum()),
                    losses=int((diff<0).sum()),pp=[100*float(diff.mean()),*ci.tolist()],
                    answers_up=int((delta>0).sum()),answers_down=int((delta<0).sum()))
    return out


def main():
    root=D.parent
    receipt=root/'history-bank01/receipt.json'
    bank=read(receipt)
    assert bank['writer']==sha(HERE/'history_bank.py') and bank['rows']==digest(bank['index'])
    assert bank['projected_anchor_and_target'] and bank['withheld_future']
    assert len({r['id'] for r in bank['index']})==len(bank['index'])
    assert sorted(r['id'] for r in bank['index'] if r['part']==1)==bank['held_ids']
    n,m,t=bank['counts']
    ref=read(D/'coverage6400-03/evaluation/base-dev.json')
    assert ref['checkpoint']==bank['model'] and ref['sha256']==digest(ref['rows'])
    assert ref['driver']==sha(HERE/'factor_eval.py')
    source={r['id']:r for r in ref['rows'] if r['response']=='zh'}
    assert set(source)=={r['id'] for r in bank['index'] if r['part']==2}
    def decode(value):
        return np.frombuffer(bytes.fromhex(value),dtype='u1').reshape(-1,3)
    answers=[]
    gpu=[]
    for i,row in enumerate(bank['index']):
        if row['part']!=2:continue
        r=source[row['id']]
        assert r['offsets']==row['offsets'] and len(r['offsets'])==row['n']
        answers.extend([i]*row['n'])
        gpu.append(decode(r['fixed'])&1)
    gpu=np.concatenate(gpu)
    assert len(answers)==len(gpu)==t
    ids,labels=np.unique(answers,return_inverse=True)
    assert len(ids)==57 and (np.diff(ids)==1).all()
    draws=np.random.default_rng(2026120918).multinomial(len(ids),np.full(len(ids),1/len(ids)),size=5000)
    joined={}
    fits={}
    inputs={}
    for name,script in [('history-fit03','history_fit.py'),('history-layers01','history_layers.py')]:
        path=root/name
        fit=read(path/'fit.json')
        obs=read(path/'discrete.json')
        assert obs['fit']==sha(path/'fit.json') and fit['driver']==sha(HERE/script)
        assert fit['receipt']==sha(receipt) and fit['split']==[n,m,t]
        assert obs['answers']==answers and obs['tune']==m and obs['dev']==t
        assert obs['columns']==['selected','unary','covered']
        if name=='history-fit03':
            again=read(path/'repeat.json')
            assert again['writer']==sha(HERE/'history_predict.py')
            assert {k:v for k,v in again.items() if k!='writer'}=={k:v for k,v in obs.items() if k!='writer'}
            inputs['repeat']=sha(path/'repeat.json')
            ref_fit=fit
            base=decode(obs['base'])
        else:
            assert obs['writer']==sha(HERE/'history_predict.py')
            assert fit['normalization']==sha(HERE/'history_fit.py')
            assert np.array_equal(base,decode(obs['base']))
            assert all(fit[k]==ref_fit[k] for k in ('dev_baseline','ordering','receipt','split'))
        assert fit['profiles'].keys()==obs['records'].keys()
        for key,v in obs['records'].items():
            profile=fit['profiles'][key]
            assert min(profile['grid'])[1]==profile['lam']
            assert max(v['grid'],key=lambda g:g[1][0])[0]==v['selected']
            assert key not in joined
            joined[key]=v
            fits[key]=profile
        inputs[name]=dict(fit=obs['fit'],discrete=sha(path/'discrete.json'))
    def paired(a,b):
        return metrics(a,b,labels,draws)
    def value(key):
        x=decode(joined[key]['dev'])
        assert x.shape==(t,3) and (x<=1).all() and (x[:,0]<=x[:,2]).all()
        return x
    def tuning_hits(k):return max(r[1][0] for r in joined[k]['grid'])
    best=max((s for s in joined if s.startswith('draft_plus_layer_')),key=tuning_hits)
    summaries={}
    den=np.asarray(ref_fit['dev_baseline'])
    for k,r in joined.items():
        f=fits[k]
        assert np.isclose(1-np.sum(f['dev_sse'])/den.sum(),f['dev_r2'])
        summaries[k]=dict(alpha=r['selected'],tuning_hits=tuning_hits(k),lam=f['lam'],dev_r2=f['dev_r2'],
                 vs_base=paired(base,value(k)),fixed_quarter=paired(base,decode(r['fixed_quarter'])))
        print(k,tuning_hits(k),summaries[k]['vs_base']['selected'])
    comparisons={}
    for a,b in [(best,'draft_history'),('draft_fused','draft_history'),('draft_fused',best),
                ('draft_fused_permuted','draft_fused_history'),('draft',best),('draft_history','draft_fused_history')]:
        diff=np.asarray(fits[a]['dev_sse'])-np.asarray(fits[b]['dev_sse'])
        ci=np.quantile((draws@diff)/(draws@den),[.025,.975])
        key=b+'-vs-'+a
        comparisons[key]=dict(discrete=paired(value(a),value(b)),delta_r2=[float(diff.sum()/den.sum()),*ci.tolist()])
        print(key,comparisons[key]['discrete']['selected'])
    bc=paired(gpu,base)
    print('CPU vs GPU',bc)
    write(DEST/'history-readout.json',dict(driver=sha(Path(__file__)),inputs=inputs,receipt=sha(receipt),
         gpu_reference=ref['sha256'],draws=5000,cluster='whole answer',counts=bank['counts'],answers=len(ids),
         cpu_repeat_identical=True,cpu_vs_gpu=bc,chosen_on_train=best,profiles=summaries,contrasts=comparisons))


if __name__=='__main__':main()
