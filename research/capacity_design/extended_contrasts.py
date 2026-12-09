"""Verify matched controls and compare replay outcomes without consulting the test split."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from analyze_factor import D,digest,comparison
from analyze_micro import HERE,DEST,sha,read,write
from compare_coverage import arm
from sparse_schedule import plans


def schedule(tag):
    obj=read(D/tag/'schedule.json')
    p=read(D/tag/'protocol.json')
    assert p['tag']==tag and digest(obj)==p['schedule']['sha256'] and len(obj)==p['steps']
    assert sum(len(v['anchors']) for batch in obj for v in batch)==p['schedule']['anchors']
    assert sum(v['slots'] for batch in obj for v in batch)==p['schedule']['slots']
    assert {a['id'] for part in obj for a in part}.isdisjoint(p['cal']['rows'])
    return p,obj


def controls(study):
    out={}
    if study=='reach':
        names=['coverage6400-03','reach6400-fix','reach6400-protect']
        orig,data=schedule(names[0])
        counts=None
        for t in names[1:]:
            p,x=schedule(t)
            assert p['paired_parent']==digest(orig) and x==data
            assert p['protect']==t.endswith('-protect') and p['repair']['teacher_projection']
            assert p['repair']['without_head_equal']
            assert p['code']['reach_guard.py']==sha(HERE/'reach_guard.py')
            log=read(D/t/'reach.json')
            assert log['protocol']==digest(p)
            if counts is not None:assert counts==log['counts'] and cal==p['repair']
            counts,cal=log['counts'],p['repair']
        out.update(counts=counts,calibration=cal)
    elif study=='sparse':
        names=['mixed1200-B','mixed1200-C','sparse1200-warm','sparse1200-spread']
        a,short=schedule(names[0])
        b,mixed=schedule(names[1])
        orders,receipt=plans(short,mixed)
        for tag in names[2:]:
            s,grid=schedule(tag)
            assert grid==orders[s['context']] and s['matched_updates']==receipt
            assert s['controls']==[digest(a),digest(b)]
            assert s['code']['sparse_schedule.py']==sha(HERE/'sparse_schedule.py')
        assert orders['warm'][:800]==mixed[:800]
        u,v=[arm(tag)[2](800,'dev')[0] for tag in names[1:3]]
        out.update(matched=receipt,identical_800_weights=u['checkpoint']==v['checkpoint'],
                   identical_800_dev=u['sha256']==v['sha256'])
    else:
        names=['full9600-random','full9600-tile']
        a,random=schedule(names[0])
        b,tiles=schedule(names[1])
        assert a['tile_inventory']==b['tile_inventory'] and a['code']==b['code']
        assert a['code']['full_pass.py']==sha(HERE/'full_pass.py')
        assert a['code']['full_trial.py']==sha(HERE/'full_trial.py')
        assert a['ordered_replies']==b['ordered_replies']==digest([[v['id'] for v in batch] for batch in tiles])
        for left,right in zip(random,tiles,strict=True):
            assert len({r['id'] for r in left})==4 and len({r['bucket'] for r in left})==1
            for u,v in zip(left,right,strict=True):
                assert len(u['anchors'])==len(v['anchors'])==24
                assert all(u[k]==v[k] for k in u if k not in ('anchors','slots','prediction_slots'))
        for s,grid in [(a,random),(b,tiles)]:
            seen=set()
            per=Counter()
            for step,batch in enumerate(grid,1):
                for visit in batch:
                    loc=visit['anchors']
                    assert loc==list(range(loc[0],loc[0]+24))
                    assert visit['prompt_tokens']<=loc[0] and loc[-1]<visit['input_tokens']-1
                    assert sum(min(7,visit['input_tokens']-1-i) for i in loc)==visit['slots']
                    for i in loc:
                        key=visit['id'],i
                        if key not in seen:
                            seen.add(key)
                            per[visit['bucket']+'/'+visit['lang']]+=1
                if step in s['checkpoints']:
                    assert s['coverage'][str(step)]==dict(total=len(seen),by_group=dict(per))
            out[s['placement']]=dict(unique=s['coverage'],supervision=s['schedule']['groups'])
        out['ordered_replies']=a['ordered_replies']
    return names,out


def compare(left,right):
    a,_,before=arm(left)
    b,_,after=arm(right)
    for k in ('cal','seed','steps','batch','width','lr','terms','bank_receipt','checkpoints'):
        assert a[k]==b[k],k
    assert a['schedule']['anchors']==b['schedule']['anchors']
    result={}
    for step in a['checkpoints']:
        out={}
        for phase in ('dev','training'):
            x,tx=before(step,phase)
            y,ty=after(step,phase)
            assert x['ids']==y['ids']
            if phase=='dev':
                assert len(x['rows'])==a['bank_receipt']['valid']['rows']
            groups={'all':lambda r:True,'actual_zh':lambda r:r['response']=='zh'}
            if phase=='dev':
                for lang in ('zh','ja','ko','en','code'):
                    groups['prompt_'+lang]=lambda r,l=lang:r['lang']==l
                if len(x['rows'])==120:
                    groups.update(short_zh=lambda r:r['response']=='zh' and r['bucket']=='short',
                                  long_zh=lambda r:r['response']=='zh' and r['bucket']!='short')
                    for length in ('short','medium','long'):
                        for lang in ('zh','ja','ko','en','code'):
                            groups[lang+'_'+length]=lambda r,l=lang,c=length:r['lang']==l and r['bucket']==c
            out[phase]={k:comparison(x,y,pred)[0] for k,pred in groups.items()}
            out['gpu_seconds']=[tx,ty]
        result[step]=out
        q=out['dev']['actual_zh']
        print(left,right,step,np.round(q['al_percent'],3),'checks',
              q['counts']['ref_calls'],q['counts']['calls'],'first +/-',q['counts']['gains'],q['counts']['losses'],
              'fit',round(out['training']['actual_zh']['al_percent'][0],2),flush=True)
    return dict(left=left,right=right,protocols=[digest(a),digest(b)],results=result)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('study',choices=['reach','sparse','full'])
    which=parser.parse_args().study
    tags,proof=controls(which)
    pairs=[(a,b) for j,b in enumerate(tags) for a in tags[:j]]
    values=[compare(a,b) for a,b in pairs]
    if which=='sparse':
        threshold={}
        for pair in values:
            if pair['left']!=tags[0] or pair['right'] not in tags[2:]:continue
            d=pair['results'][4800]['dev']
            short,long=[d[k]['counts'] for k in ('short_zh','long_zh')]
            assert (short['ref_calls'],long['ref_calls'])==(5048,401)
            threshold[pair['right']]=dict(short=short['calls'],long=long['calls'],
                    retained_fraction=(401-long['calls'])/43,
                    passes=short['calls']<=5048 and long['calls']<=366)
        proof['retention']=threshold
    write(DEST/(which+'-contrasts.json'),dict(controls=proof,pairs=values,draws=5000,
          pairing=sha(HERE/'analyze_factor.py'),driver=sha(Path(__file__))))
