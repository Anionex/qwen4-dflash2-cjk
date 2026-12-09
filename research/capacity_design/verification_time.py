"""Within-prompt timing sensitivity on equal-length answers. No synthetic timing samples."""
import argparse
from pathlib import Path
import numpy as np
from online import read,load,dumps,pin,sha


def paired_fit(values,weights):
    # Coordinates are prompt, model, trial, [verification count, elapsed ms].
    # Using repeat differences holds both prompt and weights fixed. Center each
    # model's differences across prompts to remove a trial-wide run offset.
    if values.ndim!=4 or values.shape[2:]!=(2,2):raise ValueError('expected paired trials')
    difference=values[:,:,1]-values[:,:,0]
    x,y=difference.transpose(2,0,1)
    n=weights.sum(1,keepdims=True)
    scatter=lambda u,v:(weights@(u*v)-(weights@u)*(weights@v)/n).sum(1)
    xx,xy,yy=scatter(x,x),scatter(x,y),scatter(y,y)
    if xx[0]<=0:raise ValueError('no within-prompt change in verification count')
    valid=(xx>0)&(yy>0)
    slope=np.divide(xy,xx,out=np.full_like(xy,np.nan),where=valid)
    r2=np.divide(xy**2,xx*yy,out=np.full_like(xy,np.nan),where=valid)
    return slope,r2


def interval(x):
    assert np.isfinite(x[0])
    keep=x[1:][np.isfinite(x[1:])]
    if len(keep)<.99*(len(x)-1):raise ValueError('insufficient valid resamples')
    return [float(x[0]),*np.quantile(keep,[.025,.975]).tolist()]


def diagnostic(runs,ids,winner):
    names=sorted(runs)
    vals=np.array([[[[runs[m][i,t]['verify'],runs[m][i,t]['elapsed_ns']/1e6] for t in (0,1)]
                     for m in names] for i in ids],dtype=float)
    n=len(ids)
    assert n>=10 and np.all(vals>0)
    weights=np.vstack((np.ones(n),np.random.default_rng(2026120919).multinomial(n,np.full(n,1/n),size=5000)))
    slope,r2=paired_fit(vals,weights)
    assert 0<slope[0]<100
    original,candidate=[weights@vals[:,names.index(m)].sum(1) for m in ('original',winner)]
    base_checks,base_ms=original.T
    checks,elapsed=candidate.T
    target_ms=base_ms/1.2
    excess=elapsed-target_ms
    # At fixed output count, reaching 1.2x original throughput requires
    # shortening the candidate time to the original time divided by 1.2.
    remaining=np.divide(excess,slope,out=np.full_like(slope,np.nan),where=slope>0)
    required=checks-remaining
    tokens=weights.sum(1)*256
    est=np.divide(tokens,required,out=np.full_like(tokens,np.nan),where=required>0)
    return dict(prompts=n,resamples=5000,models=names,output_tokens=int(tokens[0]),
                nonzero_repeat_differences=int(np.count_nonzero(vals[:,:,1,0]-vals[:,:,0,0])),
                slope_ms=interval(slope),r2=interval(r2),base_checks=int(base_checks[0]),checks=int(checks[0]),
                base_tps=interval(1000*tokens/base_ms),candidate_tps=interval(1000*tokens/elapsed),
                observed_gain_pct=interval(100*(base_ms/elapsed-1)),actual_al=interval(tokens/checks),
                target_seconds=float(target_ms[0]/1000),remaining_seconds=float(excess[0]/1000),
                estimated_fewer_checks=interval(remaining),estimated_fewer_pct=interval(100*remaining/checks),
                estimated_target_al=interval(est))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('panel',type=Path)
    panel=p.parse_args().panel
    _,runs=read(panel)
    winner=load(panel/'decision.json')['winner']
    keys=sorted({i for i,t in runs['original'] if runs['original'][i,t]['lang']=='zh'})
    assert all({t for i,t in r}=={0,1} for r in runs.values())
    same=[i for i in keys if all(r[i,t]['answer']=='zh' and r[i,t]['marker']=='no_marker'
                                 and r[i,t]['n']==128 for r in runs.values() for t in (0,1))]
    short=[i for i in same if runs['original'][i,0]['input_tokens']+128<=4096]
    groups={}
    for name,ids in [('equal_128',same),('short_equal_128',short)]:
        v=diagnostic(runs,ids,winner)
        groups[name]=dict(v,ids=ids)
        print(name,v['prompts'],{k:np.round(v[k],3).tolist() for k in
              ('slope_ms','r2','observed_gain_pct','actual_al','estimated_fewer_pct','estimated_target_al')})
    pin(panel/'verification-time.json',dumps(dict(winner=winner,groups=groups,driver=sha(Path(__file__)),
       source=sha(panel/'trials.jsonl'),selection=sha(panel/'decision.json'),
       method='Differences across repeats at fixed prompt, mode and 128 output tokens, centered within each mode.',
       scope='Descriptive linear extrapolation. No assumption that future weights will achieve the estimated AL.')))


if __name__=='__main__':main()
