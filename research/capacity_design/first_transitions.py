"""At matched native starts, separate shortlist entry from changes within the shortlist."""
from collections import Counter
from pathlib import Path
import numpy as np
from analyze_factor import D,digest
from analyze_micro import DEST,HERE,sha,read,write
from matched_readout import untrained
from compare_coverage import arm
from shared_errors import records


def extract(row):
    data=np.frombuffer(bytes.fromhex(row['fixed']),dtype='u1').reshape(-1,3)
    assert len(data)==len(row['offsets']) and ((data[:,0]&1)<=(data[:,2]&1)).all()
    assert int((data[:,0]&1).sum())==row['counts']['hit']
    return ((data[:,0]&1)+(data[:,2]&1)).tolist()


def report(rows):
    grouped={}
    for ident,group in rows.items():
        q=np.bincount([i*3+j for i,j in group],minlength=9)
        if q.sum():grouped[ident]=q
    if not grouped:return None
    x=np.stack(list(grouped.values()))
    n=len(x)
    z=x.sum(0).reshape(3,3)
    samples=np.random.default_rng(2026120919).multinomial(n,np.full(n,1/n),size=5000)
    draw=np.vstack((x.sum(0),samples@x)).reshape(-1,3,3)
    def delta(j,k):
        d=draw[:,j,k]-draw[:,k,j] if j is not None else draw[:,:2,k].sum(1)-draw[:,k,:2].sum(1)
        values=100*d/draw.sum((1,2))
        return dict(net=int(d[0]),pp=[float(values[0]),*np.quantile(values[1:],[.025,.975]).tolist()])
    assert delta(0,2)['net']+delta(1,2)['net']==delta(None,2)['net']
    return dict(answers=n,positions=int(z.sum()),matrix=z.tolist(),entry_hit=delta(0,2),rank_hit=delta(1,2),
                admission_only=delta(0,1),total=delta(None,2))


def analyze(meta,x,y):
    assert x['ids']==y['ids']
    groups={}
    for r,s in zip(x['rows'],y['rows'],strict=True):
        assert all(r[k]==s[k] for k in ('id','response','offsets','bucket','lang','focus'))
        ident=r['id']
        d=meta[ident]
        assert d['response']==r['response'] and [v[0] for v in d['visits']]==r['offsets']
        for before,after,(_,prob,novel,_,focus) in zip(extract(r),extract(s),d['visits'],strict=True):
            lang=r['response']
            keys=['actual_'+lang,'prompt_'+r['lang']]
            if lang=='zh':
                keys+=['zh_'+r['bucket'],'zh_'+('high' if prob>=.9 else 'medium_conf' if prob>=.5 else 'low')]
                if novel:keys.append('zh_first_han')
                if focus:keys.append('zh_confident_first_han')
                if prob>=.9 and not novel:keys.append('zh_high_other')
            for k in keys:groups.setdefault(k,{}).setdefault(ident,[]).append((before,after))
    return {k:report(v) for k,v in groups.items()}


def main():
    tag='full9600-tile'
    spec,_,get=arm(tag)
    q=read(D/'full9600-radix/protocol.json')
    assert q['matched_full']==digest(spec)
    base=untrained('full9600-radix','original',q)
    inco=untrained(tag,'incoai',spec)
    assert spec['bank_receipt']==q['bank_receipt']
    proof=spec['bank_receipt']['valid']['hash']
    rows={r['id']:r for r in records(D.parent/'stage2640-all/valid.jsonl',proof)}
    assert len(rows)==120
    out={}
    for step in spec['checkpoints']:
        new=get(step,'dev')[0]
        results={name:analyze(rows,obj,new) for name,obj in [('original',base),('incoai',inco)]}
        out[step]=dict(traces=new['sha256'],results=results)
        for k in ['actual_zh','zh_first_han','zh_confident_first_han','zh_high_other','zh_medium_conf','zh_low']:
            z=results['original'][k]
            print(step,k,z['positions'],*[z[t]['net'] for t in ('entry_hit','rank_hit','admission_only','total')],
                  np.round(z['total']['pp'],3))
    write(DEST/'tile-transitions.json',dict(driver=sha(Path(__file__)),reference=base['sha256'],
           incoai=inco['sha256'],validation=proof,draws=5000,checkpoints=out,
           states=['absent','admitted but missed','selected'],axes=['before','after'],
           definitions=dict(entry_hit='absent to selected minus reverse',rank_hit='admitted miss to selected minus reverse',
                            admission_only='absent to admitted miss minus reverse')))


if __name__=='__main__':main()
