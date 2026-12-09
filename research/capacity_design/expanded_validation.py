"""Reproduce the second screen, the expanded validation gate, and the final same-card decision."""
import argparse
from pathlib import Path
from analyze_micro import ROOT,DEST,HERE,sha,read,write
from analyze_factor import digest
from online import pin,dumps,read as load_runs,ranking,compare_decisions,LOCK
from release_panel import PANEL,PLAN,ORIGINS,inspect,checkpoint


STUDIES={'Tiled9600':'full9600-tile','RandomWindows':'full9600-random',
         'Spread':'sparse1200-spread','Guided':'guided6400-01','RadixLong':'full9600-radix'}
NEXT=DEST/'expanded-validation'


def pick(name):
    tag=STUDIES[name]
    data=read(DEST/(tag+'.json'))
    spec=data['protocol']
    assert spec['tag']==tag and spec['bank_receipt']['teacher']==LOCK['teacher']['revision']
    assert spec.get('initialization','incoai')==('original' if name=='RadixLong' else 'incoai')
    assert spec['arms']==['B'] and spec['steps']==spec['checkpoints'][-1]
    counts={}
    for step in spec['checkpoints']:
        d=data['results']['B-'+str(step)]
        c=d['changes']['actual_zh']['counts']
        assert (c['rows'],c['ref_calls'])==((57,5204) if name=='Guided' else (69,5613))
        assert c['calls']>0 and c['calls']<=c['tokens']
        assert d['weights']==d['stats']['sha256'] and step==d['stats']['step']
        counts[step]=c['calls']
    best=min(counts,key=lambda s:(counts[s],s))
    if name=='Tiled9600':assert (best,counts[best])==(9600,5346)
    return dict(tag=tag,step=best,calls=counts[best],by_step={str(k):v for k,v in counts.items()},
                protocol=digest(spec),summary=sha(DEST/(tag+'.json')))


def prior():
    sources,runs=load_runs(PANEL)
    assert set(sources)==set(PLAN)|{'incoai','original'}
    result=ranking(sources,runs,list(PLAN),2000,protect=True)
    compare_decisions(result,read(PANEL/'decision.json'))
    return result['winner']


def qualify(results):
    if results['Tiled9600']['calls']!=5346:raise ValueError('wrong reference')
    def order(k):return results[k]['calls'],results[k]['step'],k
    extra=min(('RandomWindows','Spread'),key=order)
    chosen=['Tiled9600']
    for name,limit in [(extra,5346),('Guided',4988),('RadixLong',5346)]:
        if results[name]['calls']<limit:chosen.append(name)
    return chosen


def promote():
    results={k:pick(k) for k in STUDIES}
    winner=prior()
    names=[winner]+qualify(results)
    gate=dict(prior_winner=winner,previous=sha(PANEL/'decision.json'),trials=results,eligible=names,
              raw_counts='fewer checks on fixed complete Chinese validation answers, ties use earlier step',
              thresholds=dict(short=4988,combined=5346),driver=sha(Path(__file__)))
    return gate


def verify(name,source=None):
    if name in PLAN:return inspect(name,source)
    choice=pick(name)
    origin=checkpoint(choice['tag'],choice['step'])
    if name=='RadixLong':
        origin.update(base=LOCK['original']['revision'],driver=sha(HERE/'export_radix.py'))
    folder=(source or ORIGINS)/name
    assert read(folder/'origin.json')==origin
    receipt=read(folder/'roundtrip.json')
    assert receipt['bitwise_equal'] and receipt['config_differences']=={}
    assert receipt['elements']==395158784 and receipt['tensors']==81
    if source:
        assert sha(folder/'serving/model.safetensors')==receipt['export_sha256']
        for f in ('origin.json','roundtrip.json','serving/config.json'):
            pin(ORIGINS/name/f,(folder/f).read_bytes())
    return origin,receipt['export_sha256'],sha(folder/'serving/config.json')


def check(release=False):
    gate=promote()
    assert gate==read(NEXT/'gate.json')
    sources,runs=load_runs(NEXT)
    assert set(sources)==set(gate['eligible'])|{'incoai','original'}
    proof=NEXT/'decision.json'
    result=ranking(sources,runs,gate['eligible'],2000,protect=True)
    diff=compare_decisions(result,read(proof))
    for name,stats in result['candidates'].items():
        _,weight,conf=verify(name)
        assert (weight,conf)==(stats['weights'],stats['config'])
    name=result['winner']
    identity,weight,conf=verify(name)
    if release:
        d=DEST.parent/'release'
        lock=read(d/'candidate.lock.json')
        receipt=read(d/'freeze.json')
        assert lock['panel']=='independent' and lock['step']==identity['step']
        assert lock['validation_selection']['sha256']==sha(proof)
        assert lock['candidate_sha256']==receipt['candidate_sha256']==weight
        assert lock['config_sha256']==receipt['config_sha256']==conf
        assert receipt['lock_sha256']==sha(d/'candidate.lock.json')
        assert lock['validation_selection']['roundtrip_sha256']==sha(ORIGINS/name/'roundtrip.json')
    print('verified',name,identity['step'],weight,result['guard'],diff)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--pick',choices=STUDIES)
    p.add_argument('--record',nargs='+',choices=STUDIES)
    p.add_argument('--gate',action='store_true')
    p.add_argument('--release',action='store_true')
    a=p.parse_args()
    if a.pick:print(pick(a.pick))
    elif a.record:
        for n in a.record:print(n,verify(n,ROOT/'.run/analysis/capacity-v1/c/exports')[1])
    elif a.gate:
        gate=promote()
        pin(NEXT/'gate.json',dumps(gate))
        print(' '.join(gate['eligible']))
    else:check(a.release)
