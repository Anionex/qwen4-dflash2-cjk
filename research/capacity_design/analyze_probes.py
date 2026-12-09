"""Aggregate the readout probes. Bootstrap answers jointly across seed replicates."""
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
from safetensors import safe_open
from analyze_micro import HERE,DATA,DEST,sha,write,read
P=DATA.parent/'probe'
SEEDS=(719,2026,3457)
ARMS=('P1','P2','P3','P3b')
def bootstrap(values,answers,draws=5000):
    keys,groups=np.unique(answers,return_inverse=True)
    by=np.zeros((len(keys),len(SEEDS)+1))
    np.add.at(by,groups,np.column_stack((np.ones(len(groups)),values.T)))
    rng=np.random.default_rng(20261209)
    counts=rng.multinomial(len(keys),np.full(len(keys),1/len(keys)),size=draws)@by
    rates=counts[:,1:]/counts[:,:1]
    est=(rates*rng.multinomial(3,[1/3]*3,size=draws)).sum(1)/3
    return (100*np.quantile(est,[.025,.975])).tolist()

def metrics(sub,ref,vis,b):
    j=ref['idx'][sub]
    flags=np.stack([d['hit'][sub] for d in vis])
    diff=flags.astype(int)-ref['hit'][sub][None].astype(int)
    change={key:float(100*(np.mean([d[key][sub].mean() for d in vis])-ref[key][sub].mean()))
               for key in ('hit','raw','coverage')}
    return dict(n=len(j),answers=len(set(b['answer'][j])),base=float(ref['hit'][sub].mean()),
        mean=float(flags.mean()),gain=(diff>0).sum(1).tolist(),loss=(diff<0).sum(1).tolist(),
        net=diff.sum(1).tolist(),delta_pp=change,delta_kl=float(np.mean([(d['kl'][sub]-ref['kl'][sub]).mean(dtype=np.float64) for d in vis])),
        paired_ci95_pp=bootstrap(diff,b['answer'][j]))

def main():
    meta=read(P/'readouts.json')
    assert meta['writer']==sha(HERE/'probe_bank.py')
    with safe_open(P/'attributes.safetensors',framework='numpy') as f:assert f.metadata()['archive']==meta['archive']
    b=load_file(P/'attributes.safetensors')
    seen=np.isin(b['truth'],b['truth'][(b['group']==0)&b['focus']])
    out=dict(bank=meta['archive'],counts=meta['counts'],seeds=SEEDS)
    for key,tag in [('main01','retention01'),('slow01','retention02')]:
        home=P/key
        plan=read(home/'plan.json')
        assert plan['inputs']==meta['archive'] and plan['driver']==sha(HERE/'probes.py')
        ref=load_file(home/'P0.safetensors')
        idx=ref['idx']
        assert np.array_equal(idx,np.where(b['focus'])[0])
        res={}
        for arm in ARMS:
            arm_res={}
            for ctl in ['paired','permuted']:
                for epoch in [1,3,8]:
                    vals=[load_file(home/f'{arm}-s{s}-{ctl}-e{epoch}.safetensors') for s in SEEDS]
                    assert all(np.array_equal(v['idx'],idx) for v in vals)
                    m={}
                    for i,group in enumerate(['fit','same','source']):
                        mask=b['group'][idx]==i
                        m[group]=metrics(mask,ref,vals,b)
                        if ctl=='paired' and epoch==1 and i>0:
                            for state in [True,False]:
                                m[group+('_seen' if state else '_unseen')]=metrics(mask&(seen[idx]==state),ref,vals,b)
                    arm_res[ctl+str(epoch)]=m
            res[arm]=arm_res
        out[key]=dict(rate=plan['rate'],results=res)
        home=P/tag
        hold=read(home/'plan.json')
        assert hold['bank']==meta['archive'] and hold['writer']==sha(HERE/'retain_readouts.py')
        base=load_file(home/'base.safetensors')
        ix=base['idx']
        assert np.array_equal(ix,np.where(b['group']!=0)[0])
        res={}
        for arm in ARMS:
            res[arm]={}
            for scale in [.125,.5,1.]:
                vals=[load_file(home/f'{arm}-s{s}-a{scale}.safetensors') for s in SEEDS]
                assert all(np.array_equal(v['idx'],ix) for v in vals)
                m={k:metrics(mask,base,vals,b) for k,mask in [('all',np.ones(len(ix),dtype=bool)),
                      ('focus',b['focus'][ix]),('other',~b['focus'][ix])]}
                res[arm][str(scale)]=m
                if scale==1.:
                    print(tag,arm,m['focus']['net'],m['other']['net'],round(m['all']['delta_pp']['hit'],2))
        out[tag]=dict(rate=hold['rate'],results=res)
    write(DEST/'probes.json',out)
if __name__=='__main__':main()
