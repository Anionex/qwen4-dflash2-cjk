"""Historical run verification, trajectories, and validation-only exposure counts."""
import json
import numpy as np
from analyze import read,dump,load,weight,sha,W,S,OUT,HOMES,HERE,R,bank,G
from credit import exposure

def history():
    blend=read(W/'blends/CE-Early100/blend.json')
    for side,folder,step in [('left',S/'runs/C',400),('right',W/'pilot/early-128/C',100)]:
        v=blend[side]
        assert blend[side+'_weight']==.5 and v['step']==step
        assert 'objective' not in read(folder/'run.json')['options']
        assert v['model_sha256']==read(folder/f'step-{step:06d}/roundtrip.json')['export_sha256']
        assert v['run_sha256']==sha(folder/'run.json')
    checks=read(OUT/'loss-check.json')
    assert checks['script']==sha(HERE/'loss_check.py') and len(checks['rows'])==20
    assert all(r['computed']==r['logged'] and r['prefix']==r['logged_prefix'] for r in checks['rows'])
    baseline=read(W/'pilot/runs/incoai/validation.json')
    ref=read(W/'pilot/runs/incoai/run.json')
    samples=lambda d:[(r['id'],r['tokens'],r['prompt_tokens'],r['slots']) for r in d['rows']]
    key=lambda d:{l:d['groups'][l] for l in ['zh','en','code']}
    stats={'init':key(baseline)}
    runs={}
    for tag,dir in HOMES.items():
        home=S/dir/'C'
        run=read(home/'run.json')
        assert ref['sha256']['val']==run['sha256']['val']
        a=read(home/'audit.json')
        assert a['complete'] and a['step']==500 and a['totals']['anchors']==96000
        assert read(home/'alignment.json')['future_max_abs_diff']==0
        assert sha(home/'schedule.json')==G['schedule']
        progress=[r for r in map(json.loads,(home/'progress.jsonl').open()) if r['event']=='train']
        assert [r['step'] for r in progress]==list(range(1,501))
        assert all(v['examples']==[e['id'] for e in u] for v,u in zip(progress,read(home/'schedule.json'),strict=True))
        norm=np.array([r['grad_norm'] for r in progress])
        rates=np.array([r['lr'] for r in progress])
        runs[tag]=dict(options=run['options'],gradient_min=float(norm.min()),gradient_median=float(np.median(norm)),
              clipped=int((norm>run['options']['clip']).sum()),lr_sum=float(rates.sum()),lr_final=float(rates[-1]),
              last100_share=float(rates[-100:].sum()/rates.sum()),run=sha(home/'run.json'),
              progress=sha(home/'progress.jsonl'),weights=read(OUT/f'cross-{tag}.json')['weights'],export=weight(tag))
        for step in [100,200,300,400,500]:
            p=home/f'step-{step:06d}'
            d=read(p/'validation.json')
            assert samples(d)==samples(baseline) and read(p/'roundtrip.json')['bitwise_equal']
            stats[tag+str(step)]=key(d)
    for t,home in [('early',W/'pilot/early-128/C'),('deep',S/'deep/C'),('prefix',S/'prefix/C'),
                   ('live',W/'live-complete/live'),('zh70',S/'zh70/C')]:
        opts=read(home/'run.json')['options']
        assert opts.get('objective','ce')=='ce'
        runs[t]=dict(options=opts)
        for p in sorted(home.glob('step-*/validation.json')):
            d=read(p)
            if samples(d)==samples(baseline):stats[t+str(int(p.parent.name.split('-')[-1]))]=key(d)
    dump('history-summary',dict(runs=runs,validation=stats,loss_checks=checks['rows'],schedule=G['schedule']))
    print('verified',len(stats),'historical snapshots',[(k,runs[k]['clipped']) for k in HOMES])

def transfer():
    rows,b=load('credit','init')
    _,post=load('credit','kl')
    x,_=exposure(rows,b)
    q=R.read_bank(OUT.parent/'cross-v1','main01',R.vocabulary(),True)[1]
    p=[r for r in q if r['slot']==1 and r['scenario']!='copy' and 'uniform_hit' in r
       and r['kind']=='novel' and r['lang']=='zh']
    words=np.array([r['token'] for r in p])
    bad=np.array([not r['uniform_covered'] for r in p])
    h=np.array([r['pmax'] for r in p])
    new=x['zh']&x['first']&x['teacher_new']&x['teacher_han']
    hh=(b['pmax']>=.9)
    groups={'all_zh':x['zh'],'zh_first':x['zh']&x['first'],'zh_new':new,
           'zh_new90_out':new&hh&(b['covered']==0),'zh_new99_out':new&(b['pmax']>=.99)&(b['covered']==0),
           'zh_new90':new&hh,'zh_new90_wrong':new&hh&(b['hit']==0),'zh_new90_correct':new&hh&(b['hit']==1),
           'zh_new_out':new&(b['covered']==0),'zh_new_in':new&(b['covered']==1)}
    out={}
    for name,g in groups.items():
        count=np.bincount(b['target'][g].astype(int),minlength=248320)
        item=out[name]=dict(total=int(g.sum()),distinct=int((count>0).sum()),
            initial_hit=int(b['hit'][g].sum()),final_hit=int(post['hit'][g].sum()),
            initial_in=int(b['covered'][g].sum()),final_in=int(post['covered'][g].sum()),
            median_rank=[float(np.median(v['rank'][g])) for v in [b,post]],
            recovered=int((g&(post['hit']>b['hit'])).sum()),lost=int((g&(post['hit']<b['hit'])).sum()),
            sampled_diff=int((g&(b['sampled']!=b['target'])).sum()))
        for k,mask in [('all',np.ones(len(p),bool)),('out',bad),('high_out',bad&(h>=.9))]:
            v=count[words[mask]]
            item[k]=dict(n=len(v),absent=int((v==0).sum()),median=float(np.median(v)))
    dump('transfer-summary',out)
    print('transfer',out['zh_new90_out'])

if __name__=='__main__':
    history()
    transfer()
