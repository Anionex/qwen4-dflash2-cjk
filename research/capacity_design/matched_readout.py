"""Check full schedules, report same-prefix errors and count whole-answer verifications."""
import argparse
from pathlib import Path
import numpy as np
from analyze_micro import HERE,DEST,sha,read,write
from analyze_factor import D,digest,comparison
from compare_coverage import arm
from extended_contrasts import schedule,compare
from online import LOCK


def untrained(tag,key,p,cohort='dev'):
    name='base' if key=='incoai' else key
    d=read(D/tag/'evaluation'/f'{name}-{cohort}.json')
    assert d['protocol']==digest(p) and d['driver']==sha(HERE/'factor_eval.py')
    assert d['step']==0 and d['cohort']==cohort and d['independent_walk']
    assert d['checkpoint']==LOCK[key]['files']['model.safetensors']['sha256']
    assert d['sha256']==digest(d['rows']) and d['bank']==p['bank_receipt']
    return d


def strata(a,b):
    assert a['ids']==b['ids'] and a['bank']==b['bank']
    groups={'actual_zh':lambda r:r['response']=='zh','short_zh':lambda r:r['response']=='zh' and r['bucket']=='short',
            'long_zh':lambda r:r['response']=='zh' and r['bucket']!='short','all':lambda r:True}
    for k in ('zh','ja','ko','en','code'):groups['prompt_'+k]=lambda r,l=k:r['lang']==l
    out={k:comparison(a,b,f)[0] for k,f in groups.items()}
    q=out['actual_zh']
    c=q['counts']
    print(c['ref_calls'],c['calls'],np.round(q['al_percent'],3),c['gains'],c['losses'],c['coverage_diff'],
          round(q['kl_change'],6),flush=True)
    return dict(before=a['sha256'],after=b['sha256'],groups=out)


def initial(include_radix):
    left,right='full9600-tile','full9600-radix'
    p,_,get=arm(left)
    q=read(D/right/'protocol.json')
    assert q['initialization']=='original' and q['initial_revision']==LOCK['original']['revision']
    assert q['initial_weights']==LOCK['original']['files']['model.safetensors']['sha256']
    assert q['matched_full']==digest(p) and q['code']['original_full.py']==sha(HERE/'original_full.py')
    assert all(q['code'][name]==h for name,h in p['code'].items())
    for k in p.keys()-{'tag','code'}:assert p[k]==q[k],k
    base=untrained(right,'original',q)
    inco=untrained(left,'incoai',p)
    contrasts={'incoai':strata(base,inco)}
    for s in p['checkpoints']:
        trained=get(s,'dev')[0]
        contrasts['tile_'+str(s)]=strata(base,trained)
    if include_radix:
        assert schedule(left)[1]==schedule(right)[1]
        assert untrained(right,'incoai',q)['rows']==inco['rows']
        _,_,second=arm(right)
        for s in q['checkpoints']:
            contrasts['radix_'+str(s)]=strata(base,second(s,'dev')[0])
        contrasts['radix_vs_tile']=compare(left,right)
    return dict(protocols=[digest(p),digest(q)],common_inputs=p['schedule']['sha256'],contrasts=contrasts)


def repeat():
    obj=read(D.parent/'repeat-prefix01.json')
    assert obj['writer']==sha(HERE/'repeat_prefix.py')
    left,right=obj['left'],obj['right']
    p,s=schedule(left)
    q,t=schedule(right)
    assert s[:800]==t[:800] and digest(s[:800])==obj['schedule']
    assert [digest(p),digest(q)]==obj['training'] and all(p[k]==q[k] for k in obj['controls'])
    a,b=[arm(n)[2](800,'dev')[0] for n in (left,right)]
    assert obj['checkpoint']==[a['checkpoint'],b['checkpoint']]
    logs=[list(map(__import__('json').loads,(D/n/'B/progress.jsonl').read_text().splitlines()))[:800]
          for n in (left,right)]
    for key,index in obj['first_log_difference'].items():
        assert index==next((i+1 for i,(x,y) in enumerate(zip(*logs,strict=True)) if x[key]!=y[key]),None)
    rows=list(obj['per_tensor'].values())
    assert obj['totals']['tensors']==len(rows)==81
    assert obj['totals']['n']==sum(v['n'] for v in rows)==395158784
    assert obj['totals']['changed']==sum(v['changed'] for v in rows)
    assert obj['totals']['changed_tensors']==sum(bool(v['changed']) for v in rows)
    assert np.isclose(obj['totals']['relative_norm']**2,sum(v['diff_norm2'] for v in rows)/sum(v['left_norm2'] for v in rows))
    return dict(replay=strata(a,b),replicate=obj)


def guided():
    left,right='coverage6400-03','guided6400-01'
    p,s=schedule(left)
    q,t=schedule(right)
    assert q['parent']==digest(p) and q['paired_tag']==left and s==t
    for k in p.keys()-{'tag','code'}:assert p[k]==q[k],k
    assert all(q['code'][k]==v for k,v in p['code'].items())
    for k in q['code'].keys()-p['code'].keys():assert q['code'][k]==sha(HERE/k)
    assert q['history']['calibrated_on']==q['cal']['rows'] and q['history']['causal']
    assert q['history']['initial_equal'] and q['history']['teacher_projection'] and q['strength']==.25
    assert q['guidance_source']==sha(D.parent/'history-coeff01/fit.json')
    fields=read(D/right/'guidance.json')
    assert fields['protocol']==digest(q)
    manifest=D.parent/'stage2400/train.jsonl'
    assert sha(manifest)==p['bank_receipt']['train']['hash']
    import json
    zh={r['id'] for r in map(json.loads,manifest.open()) if r['response']=='zh'}
    counts=[sum(len(v['anchors']) for v in u if v['id'] in zh) for u in t]
    assert fields['counts']==counts and fields['total']==sum(counts)
    return dict(calibration=q['history'],guided_anchors=sum(counts),contrast=compare(left,right))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name',choices=['initial','repeat','radix','guided'])
    name=p.parse_args().name
    ans={'initial':lambda:initial(False),'repeat':repeat,'radix':lambda:initial(True),'guided':guided}[name]()
    write(DEST/('matched-'+name+'.json'),dict(driver=sha(Path(__file__)),draws=5000,
          pairing=sha(HERE/'analyze_factor.py'),study=name,results=ans))
