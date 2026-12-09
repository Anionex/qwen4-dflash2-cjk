"""Count actual Han output per complete request second without assigning synthetic token times."""
from pathlib import Path
import argparse
from functools import lru_cache
import numpy as np
from online import read,ROOT,tokenizer,completed,token_hash,sha,pin,dumps,load
from data_audit import HAN,languages


def paired(ledger,ids,draws=5000):
    n=len(ids)
    assert n>1 and len(set(ids))==n
    rng=np.random.default_rng(20261209)
    boot=np.vstack((np.ones(n,dtype='i8'),rng.multinomial(n,np.full(n,1/n),size=draws)))
    trials=sorted({r['trial'] for r in ledger if r['id'] in ids})
    all_rates={}
    result={}
    for mode in sorted({r['mode'] for r in ledger}):
        m={(v['id'],v['trial']):v for v in ledger if v['mode']==mode}
        raw=np.array([[[m[i,t][k] for k in ('elapsed_ns','tokens','han_pieces','han_characters','split_han')]
                       for t in trials] for i in ids],dtype='i8')
        totals=boot@raw.sum(1)
        assert (totals[:,0]>0).all()
        by_trial=raw.sum(0)
        rates=totals[:,1:4]*1e9/totals[:,0,None]
        all_rates[mode]=rates
        result[mode]=dict(seconds=float(totals[0,0]/1e9),tokens=int(totals[0,1]),han_pieces=int(totals[0,2]),
                          han_characters=int(totals[0,3]),split_han=int(totals[0,4]),
                          rates=rates[0].tolist(),trials=(by_trial[:,1:4]*1e9/by_trial[:,0,None]).tolist())
    for name,a in all_rates.items():
        for ref in ('original','incoai'):
            assert (all_rates[ref]>0).all()
            delta=100*(a/all_rates[ref]-1)
            result[name]['pct_vs_'+ref]=np.vstack((delta[0],np.quantile(delta[1:],[.025,.975],axis=0))).T.tolist()
    return dict(prompts=n,trials=trials,modes=result)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--panel',type=Path,required=True)
    a=p.parse_args()
    info,runs=read(a.panel)
    tok=tokenizer(ROOT/'.run/models/teacher')
    @lru_cache(None)
    def count(t):
        return len(HAN.findall(tok.decode([t],skip_special_tokens=False)))
    zh=sorted({k[0] for k,r in runs['original'].items() if r['lang']=='zh'})
    common=set(zh)
    rows=[]
    for mode,observed in runs.items():
        path=a.source/mode/'greedy'
        assert sha(path/'raw.jsonl')==info[mode]['raw_sha256']
        meta,data=completed(path)
        assert meta==info[mode]['manifest'] and data.keys()==observed.keys()
        for key,r in sorted(data.items()):
            v=observed[key]
            if v['lang']!='zh':continue
            assert (r['id'],r['trial'])==key and v['elapsed_ns']==r['elapsed_ns']
            ids=r['output_ids']
            assert token_hash(ids)==v['output_sha256'] and len(ids)==v['n']
            text=tok.decode(ids,skip_special_tokens=False)
            _,ans,_,marker=languages(text)
            assert marker==v['marker']=='no_marker' and ans==v['answer']
            if ans!='zh':common.discard(v['id'])
            pieces=[count(i) for i in ids]
            full=len(HAN.findall(text))
            assert full>=sum(pieces)
            rows.append(dict(mode=mode,id=v['id'],trial=v['trial'],answer=ans,elapsed_ns=v['elapsed_ns'],
                             tokens=len(ids),han_pieces=sum(k>0 for k in pieces),han_characters=full,
                             split_han=full-sum(pieces)))
    results={'zh':paired(rows,zh),'zh-common':paired(rows,sorted(common))}
    check=load(a.panel/'summary.json')
    for group,v in results.items():
        for name,s in v['modes'].items():
            other=check[group][name]
            assert v['prompts']==other['ids'] and abs(s['rates'][0]-other['tps'])<1.e-10
            assert np.allclose(other['pct_vs_original'],s['pct_vs_original'][0],atol=1.e-10,rtol=0)
    pin(a.panel/'han-counts.jsonl',b''.join(map(dumps,rows)))
    proof=dict(driver=sha(Path(__file__)),source=sha(a.panel/'measurements.json'),rows=sha(a.panel/'han-counts.jsonl'),
               columns=['all output tokens','tokens individually decoding to at least one Han character',
                        'Han characters after decoding the whole answer'],denominator='pooled end-to-end request seconds',
               marker='no reasoning marker in any Chinese-prompt output',han_pattern=HAN.pattern,
               draws=5000,unit='prompt',groups=results)
    pin(a.panel/'han-throughput.json',dumps(proof))
    for name,s in results['zh-common']['modes'].items():
        print(name,np.round(s['rates'],3),np.round(s['pct_vs_original'][1],3),np.round(s['pct_vs_original'][2],3),
              'split',s['split_han'],flush=True)


if __name__=='__main__':main()
