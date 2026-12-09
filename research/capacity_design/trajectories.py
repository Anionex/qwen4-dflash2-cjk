"""Matched checkpoint differences. Each confidence interval clusters whole answers."""
from pathlib import Path
import argparse
import numpy as np
from analyze_micro import DEST,HERE,read,sha,write
from analyze_factor import D,digest,comparison
from compare_objectives import compare,exposure

def transfer(tag,step,phase):
    home=D/tag
    spec=read(home/'protocol.json')
    old,new=[read(home/'evaluation'/f'{k}-{phase}.json') for k in ['base',f'B-{step}']]
    for x in (old,new):
        assert x['protocol']==digest(spec) and x['driver']==sha(HERE/'factor_eval.py')
        assert x['cohort']==phase and digest(x['rows'])==x['sha256']
    assert old['ids']==new['ids']
    changed,_=comparison(old,new,lambda r:r['response']=='zh')
    return changed

def analyze(left,right,label,vary_rate):
    steps=read(D/right/'protocol.json')['checkpoints']
    stats={}
    for step in steps:
        pair={}
        for phase in ['dev','training']:
            diff=compare(D.parent,(left,'B',step),(right,'B',step),phase,vary_rate=vary_rate)
            pair[phase]=dict(difference=diff,left=transfer(left,step,phase),right=transfer(right,step,phase))
        stats[step]=pair
        print(label,step,'AL (dev) vs control',np.round(pair['dev']['difference']['actual-zh']['relative_al_pct'],3),
             'train/dev vs init',np.round([pair[k]['right']['al_percent'][0] for k in ('training','dev')],3),flush=True)
    doc=dict(left=left,right=right,exposure=exposure(right),contrasts=stats,code=sha(Path(__file__)),
             pairing=sha(HERE/'compare_objectives.py'),base_comparison=sha(HERE/'analyze_factor.py'),
             draws=dict(difference=20000,against_init=5000))
    write(DEST/(label+'.json'),doc)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('groups',nargs='+',choices=['rate','center','direct','relative'])
    for g in p.parse_args().groups:
        if g=='rate':analyze('window6400-01','window6400-03','learning-rate',True)
        else:analyze('window2400-01','rep2400-'+g,'alignment-'+g,False)
