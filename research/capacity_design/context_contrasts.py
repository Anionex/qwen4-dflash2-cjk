"""Compare mixed and short responses on the exact same short and long dev walks."""
import argparse
from analyze_micro import DEST,read,write,sha,HERE
from analyze_factor import D,digest,comparison
from pathlib import Path
from collections import Counter
import numpy as np

def collect(tag,step):
    root=D/tag
    p=read(root/'protocol.json')
    plan=read(root/'schedule.json')
    assert digest(plan)==p['schedule']['sha256']
    records=read(root/'B/final.json')
    assert records['identity']==digest(p) and records['log']==sha(root/'B/progress.jsonl')
    chk,=[row for row in records['checkpoints'] if row['step']==step]
    data=read(root/'evaluation'/f'B-{step}-dev.json')
    assert data['protocol']==digest(p) and digest(data['rows'])==data['sha256']
    assert data['checkpoint']==chk['sha256'] and data['driver']==sha(HERE/'factor_eval.py')
    assert len(data['rows'])==120 and data['independent_walk']
    assert {r['id'] for r in data['rows']}.isdisjoint(v['id'] for u in plan for v in u)
    return p,data,chk

def compare(left,right,step):
    a,old,sa=collect(left,step)
    b,new,sb=collect(right,step)
    assert all(a[k]==b[k] for k in ('bank','bank_receipt','width','batch','steps','seed','lr','cal','terms'))
    assert old['ids']==new['ids'] and a['schedule']['anchors']==b['schedule']['anchors']
    assert a['context']=='B' and b['context']=='C'
    subgroups=dict(all=lambda r:True,actual_zh=lambda r:r['response']=='zh',
                   short_zh=lambda r:r['response']=='zh' and r['bucket']=='short',
                   long_zh=lambda r:r['response']=='zh' and r['bucket']!='short',
                   over4k=lambda r:r['bucket']!='short')
    for lang in ('zh','ja','ko','en','code'):
        subgroups[lang]=lambda r,l=lang:r['lang']==l
        for bucket in ('short','medium','long'):
            subgroups[lang+'-'+bucket]=lambda r,l=lang,k=bucket:r['lang']==l and r['bucket']==k
    changes={k:comparison(old,new,f)[0] for k,f in subgroups.items()}
    print(step,{g:np.round(changes[g]['al_percent'],3).tolist() for g in ['actual_zh','short_zh','long_zh','over4k','all']})
    return dict(changes=changes,controls=[sa,sb],protocols=[digest(a),digest(b)],
                windows=[a['schedule'],b['schedule']])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('prefix')
    a=p.parse_args()
    names=[a.prefix+'-'+v for v in ('B','C')]
    steps=read(D/names[0]/'protocol.json')['checkpoints']
    write(DEST/(a.prefix+'-context.json'),dict(results={k:compare(*names,k) for k in steps},
             driver=sha(Path(__file__)),comparison=sha(HERE/'analyze_factor.py')))
