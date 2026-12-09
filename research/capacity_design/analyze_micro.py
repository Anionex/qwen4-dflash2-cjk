"""Validate experiment one without reloading any large model. Cluster by answer."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
DATA=ROOT/'.run/analysis/capacity-v1/a/output'
DEST=ROOT/'evidence/capacity'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def checked(p,digest):assert sha(p)==digest,p
def write(p,d):
    p.parent.mkdir(exist_ok=True,parents=True)
    p.write_text(json.dumps(d,ensure_ascii=False,allow_nan=False,indent=2)+'\n')

def analyze():
    capture=read(DATA/'capture.json')
    for k,path in dict(script=HERE/'experiment.py',initial=DATA/'initial.safetensors',
             archive=DATA/'bank.safetensors',data=ROOT/'.run/analysis/capacity-design/micro.json').items():
        checked(path,capture[k])
    base=load_file(DATA/'initial.safetensors')
    assert base['target'].shape==(864,) and min(base['confidence'])>.89
    assert capture['align']['future_max_abs_diff']==0 and capture['align']['prefix_max_abs_diff']>0
    dirs=sorted(p.parent for p in DATA.glob('*/result.json'))
    assert len(dirs)==22,len(dirs)
    rows={}
    draws=np.random.default_rng(20261209).integers(96,size=(20000,96))
    raw={}
    for root in [None]+dirs:
        if root is None:
            n=576
            metrics=base
            tag='initial'
            entry={}
        else:
            d=read(root/'result.json')
            tag=d['tag']
            n=d['n']
            checked(root/'metrics.safetensors',d['metrics'])
            checked(root/'down.safetensors',d['weight'])
            checked(HERE/'solve.py',d['script'])
            assert tag==root.name and d['data']==capture['data'] and d['full'] and not any(d['deviations'].values())
            metrics=load_file(root/'metrics.safetensors')
            assert np.array_equal(metrics['target'],base['target'])
            entry=dict(n=n,mat_sha256=d['weight'],metrics_sha256=d['metrics'],relative_w=d['solve']['relative_w'])
            if tag.startswith('margin'):
                assert d['solve']['converged'] and abs(d['solve']['relative_dual_gap'])<1e-5
                assert all(s[1]==0 for s in d['solve']['full_scan'].values())
                entry['certificate']={k:v for k,v in d['solve'].items() if k!='log'}
            if tag.startswith('teacher'):entry['design']=d['meta']['design']
            if tag.startswith('adam'):
                checked(HERE/'fit.py',d['meta']['script'])
                entry['optimizer']=d['meta']
                entry['curve']=[dict(epoch=t['epoch'],fit=t['transfer']['fit']['all']['final'],
                      dev=t['transfer']['dev']['all']['final'],relative_w=t['relative_w'])
                      for t in read(root/'progress.json') if 'transfer' in t]
        for split,j in [('fit',np.arange(n)),('dev',np.arange(576,864))]:
            t=metrics['hit'][j].astype(int)
            ref=base['hit'][j].astype(int)
            a=base['covered'][j]
            diff=t-ref
            valid=((j%3==0)&~a)|((j%3==1)&a&(ref==0))|((j%3==2)&(ref==1))
            sub=dict(n=len(j),covered=int(metrics['covered'][j].sum()),raw=int(metrics['raw'][j].sum()),
                hit=int(t.sum()),gain=int((diff>0).sum()),lost=int((diff<0).sum()),
                stable_stratum_n=int(valid.sum()),stable_stratum_hit=int(t[valid].sum()),
                kl=float(np.mean(metrics['kl'][j],dtype=np.float64)),
                sampled_prefix_matches=float(np.mean(metrics['accepted'][j],dtype=np.float64)),
                by_kind=[[int(metrics[k][j[col::3]].sum()) for k in ('covered','raw','hit')] for col in range(3)])
            if root is not None:
                x=d['transfer'][split]['all']
                assert (sub['hit'],sub['gain'],sub['lost'])==(x['final'],x['gains'],x['losses'])
            if split=='dev':
                sub['net_pp']=float(100*diff.mean())
                sub['net_pp_ci95']=np.quantile(100*diff.reshape(96,3).mean(-1)[draws].mean(1),[.025,.975]).tolist()
            entry[split]=sub
            raw[tag+'-'+split]={k:np.packbits(metrics[k][j].astype('uint8')).tobytes().hex() for k in ('hit','covered','raw')}
        rows[tag]=entry
    assert rows['margin-joint-576-0.5']['fit']['hit']==576
    write(DEST/'micro.json',dict(schema='micro-v1',capture=capture,results=rows,
         drivers={p.name:sha(p) for p in (HERE/k for k in ['experiment.py','solve.py','margin.py','fit.py'])}))
    write(DEST/'micro-bits.json',dict(format='hex, most significant bit first, right padded with zero bits',rows=raw))
    for k,x in rows.items():
        if k=='initial' or '576' in k:
            y=x['dev']
            print(k,x['fit']['hit'],y['hit'],y['gain'],y['lost'],[round(n,2) for n in y['net_pp_ci95']])
if __name__=='__main__':analyze()
