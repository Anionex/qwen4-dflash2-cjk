"""Separate transfer from memorization for single feed-forward parameter swaps."""
import argparse
from pathlib import Path
import numpy as np
from analyze_factor import D,comparison,digest
from analyze_micro import HERE,DEST,read,sha,write
from analyze_modules import load


def run(root,phase,protocol):
    original=D.parent/'module-mix01'
    parent=read(original/'protocol.json')
    assert digest(parent)==protocol['parent'] and protocol['writer']==sha(HERE/'ffn_transfer.py')
    parts=protocol['parts']
    assert set(parts)==set(parent['groups'])
    assert all((part is not None)==(parent['groups'][key]==2) for key,part in parts.items())
    assert [k for k,v in parts.items() if v=='norm']==['backbone.final_norm.weight']
    for key,part in parts.items():
        if part and part!='norm':assert part=='layer'+key.split('.')[2]
    prior=load(original,parent,phase)
    base,trained=prior[0],prior[15]
    changes={}
    inputs={}
    for name in protocol['labels']:
        stats={}
        for side in ['only','revert']:
            row=read(root/(name+'-'+side+'-'+phase+'.json'))
            assert row['direction']==side and row['group']==name
            assert row['driver']==base['driver'] and row['protocol']==digest(protocol)
            assert row['cohort']==phase and row['independent_walk']
            assert row['ids']==base['ids'] and row['sha256']==digest(row['rows'])
            inputs[name+'-'+side]=row['sha256']
            old,new=(base,row) if side=='only' else (row,trained)
            groups={'actual_zh':lambda r:r['response']=='zh','all':lambda r:True}
            if phase=='dev':
                for lang in ('zh','ja','ko','en','code'):
                    groups[lang]=lambda r,k=lang:r['lang']==k
            stats[side]={key:comparison(old,new,pred)[0] for key,pred in groups.items()}
        changes[name]=stats
        print(phase,name,*[np.round(stats[k]['actual_zh']['al_percent'],3) for k in ('only','revert')])
    return dict(phase=phase,changes=changes,input_hashes=inputs)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('tag',nargs='?',default='ffn-transfer01')
    tag=parser.parse_args().tag
    root=D.parent/tag
    p=read(root/'protocol.json')
    out={s:run(root,s,p) for s in ('dev','training')}
    write(DEST/(tag+'.json'),dict(protocol=p,results=out,driver=sha(Path(__file__)),draws=5000,
          only='Replace one original group with trained tensors.',
          revert='Full trained model relative to reverting just that group. Positive values favor trained tensors.'))
