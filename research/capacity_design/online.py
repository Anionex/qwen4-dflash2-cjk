"""Reduce full 218-prompt ordinary-engine runs and reproduce a validation decision."""
from collections import Counter,defaultdict
from pathlib import Path
import argparse,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
from bench import sha,locked_draft,params
from bench_report import completed
from check_selection import compare_decisions
from common import LOCK,token_hash,tokenizer
from data_audit import languages
from select_online import aggregate,resample,WEIGHTS
from train_groups import bucket

PROMPTS='1af5ddcc79da230706d5fdd2ca9a2cefd50161eef04f28d90431a2714e8c1f81'
REF=('incoai','original')
def load(path):return json.loads(path.read_bytes())
def pin(path,v):
    if path.exists():assert path.read_bytes()==v,path
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('xb') as f:f.write(v)
def dumps(d):return (json.dumps(d,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()

def collect(src,out,modes,teacher):
    tok=tokenizer(teacher)
    info={}
    rows=[]
    for mode in modes:
        path=src/mode/'greedy'
        m,values=completed(path)
        assert m['mode']==mode and m['split']=='validation' and m['phase']=='greedy'
        assert m['prompts_sha256']==PROMPTS and m['target']==LOCK['teacher']['revision']
        assert m['stopping']=='natural_eos_or_cap' and m['width']==8 and m['freeze'] is None
        assert sha(src/'servers'/(mode+'.json'))==m['server_json_sha256']
        if mode in LOCK:assert m['draft_sha256']==locked_draft(mode)[1]
        assert len(set(k[0] for k in values))==218 and len(values)>=436
        assert len({x['session'] for x in values.values()})==1
        assert all(r['params']==params('greedy',128,True) for r in values.values())
        info[mode]=dict(manifest=m,raw_sha256=sha(path/'raw.jsonl'),manifest_sha256=sha(path/'manifest.json'),
                        completion_sha256=sha(path/'complete.json'))
        for (ident,trial),r in sorted(values.items()):
            text=tok.decode(r['output_ids'],skip_special_tokens=False)
            raw,answer,thought,marker=languages(text)
            meta=r['meta']
            rows.append(dict(mode=mode,id=ident,trial=trial,seq=r['seq'],lang=r['lang'],suite=r['suite'],
                scenario=r['scenario'],prompt_sha256=r['prompt_sha256'],input_tokens=r['input_tokens'],
                output_sha256=token_hash(r['output_ids']),n=len(r['output_ids']),elapsed_ns=r['elapsed_ns'],
                verify=r['audit']['verify'],accepted=meta.get('spec_num_correct_drafts',0),
                proposed=meta.get('spec_num_proposed_drafts',0),hist=meta.get('spec_correct_drafts_histogram',[]),
                tail=r['audit']['truncated_tail'],finish=meta['finish_reason']['type'],
                answer=answer,stream=raw,thinking=thought,marker=marker))
    pin(out/'trials.jsonl',b''.join(map(dumps,rows)))
    pin(out/'measurements.json',dumps(dict(modes=info,rows=len(rows),table_sha256=sha(out/'trials.jsonl'),
                  detector=sha(ROOT/'scripts/data_audit.py'))))

def read(out):
    evidence=load(out/'measurements.json')
    assert sha(out/'trials.jsonl')==evidence['table_sha256']
    runs=defaultdict(dict)
    for v in map(json.loads,(out/'trials.jsonl').read_text().splitlines()):
        k=v['id'],v['trial']
        assert k not in runs[v['mode']] and v['elapsed_ns']>0 and 0<v['n']<=128
        assert sum(v['hist'])==v['verify'] and sum(i*n for i,n in enumerate(v['hist']))==v['accepted']
        assert v['proposed']==7*v['verify'] and v['n']==1+v['verify']+v['accepted']-v['tail']
        runs[v['mode']][k]=v
    info=evidence['modes']
    base=info[REF[0]]['manifest']
    assert set(runs)==set(info) and sum(map(len,runs.values()))==evidence['rows']
    for mode,values in runs.items():
        m=info[mode]['manifest']
        for k in base.keys()-{'mode','draft_sha256','draft_config_sha256','server_json_sha256'}:
            assert m[k]==base[k],(mode,k)
        assert m['prompts_sha256']==PROMPTS and m['split']=='validation'
        assert len({k[0] for k in values})==218 and values.keys()==runs[REF[0]].keys()
        for key,r in values.items():
            assert all(r[t]==runs[REF[0]][key][t] for t in
                ('lang','suite','scenario','prompt_sha256','seq','input_tokens'))
    return info,runs

def guard(runs,names):
    """Compare integer totals directly. A tie counts as preserving throughput."""
    languages=('ja','ko','en','code')
    def totals(m,l):
        return tuple(sum(r[key] for r in runs[m].values() if r['lang']==l) for key in ('n','elapsed_ns'))
    failed={m:[] for m in names}
    for lang in languages:
        n0,t0=totals('original',lang)
        assert n0*t0>0
        for m in names:
            n,t=totals(m,lang)
            assert n*t>0
            if n*t0 < n0*t:failed[m].append(lang)
    return failed

def ranking(info,runs,names,draws,protect=False):
    # aggregate() uses only the length of the sequence and the native invocation count.
    def group(name):
        return aggregate({k:dict(r,output_ids=range(r['n']),audit={'verify':r['verify']})
                          for k,r in runs[name].items()})
    ref,repeats=group(REF[0])
    assert repeats>=2 and len(set(names))==len(names) and not set(names)&set(LOCK)
    scores={}
    for mode in names:
        own,n=group(mode)
        assert n==repeats
        m=info[mode]['manifest']
        scores[mode]=resample(own,ref,draws)|dict(weights=m['draft_sha256'],config=m['draft_config_sha256'])
    losses=guard(runs,names) if protect else {k:[] for k in names}
    order=sorted(names,key=lambda k:(len(losses[k]),-scores[k]['score'],-scores[k]['speed'],k))
    first=order[0]
    result=dict(split='validation',candidate_sha256=scores[first]['weights'],config_sha256=scores[first]['config'],
                winner=first,reference=REF[0],prompts_sha256=PROMPTS,prompts=len(ref),repeats=repeats,
                weights=WEIGHTS,manifest_sha256={k:v['manifest_sha256'] for k,v in info.items()},
                ranking=order,candidates=scores,formula='Geometric mean of language-weighted speed and AL ratios against IncoAI.',
                interval='Paired prompt bootstrap within language and suite. No search correction.',draws=draws,seed=42)
    if protect:
        result['guard']=dict(reference='original',lower_tps=losses,
             rule='Minimize count of lower JA, KO, EN and code validation rates, then rank by score, speed and alias.',
             all_preserved=not losses[first])
    return result

def metrics(runs):
    grouped=defaultdict(list)
    common={r['id'] for r in runs['original'].values() if r['lang']=='zh'}
    for values in runs.values():common-={r['id'] for r in values.values() if r['answer']!='zh'}
    for key,r in runs['original'].items():
        lang=r['lang']
        context=bucket(r['input_tokens']+128)
        for tag in ['all',lang,lang+'/'+context,'context/'+context,'scenario/'+r['scenario']]:
            grouped[tag].append(key)
        if r['id'] in common:grouped['zh-common'].append(key)
    report={}
    for tag,keys in grouped.items():
        ids=sorted({k[0] for k in keys})
        rng=np.random.default_rng(20261209)
        reps=sorted({k[1] for k in keys})
        bootstrap=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=5000)
        totals={}
        stats={}
        for mode,values in runs.items():
            def v(r):
                return [r['n'],r['elapsed_ns'],r['n'] if r['verify'] else 0,r['verify'],r['accepted'],r['proposed']]
            data=np.array([[v(values[x,i]) for i in reps] for x in ids],dtype=np.int64)
            by_id=data.sum(1)
            total=by_id.sum(0)
            # Float64 keeps the ratios safe for the largest language groups.
            a,b,c,d,u,w=np.vstack((total,bootstrap@by_id)).astype(np.float64).T
            totals[mode]=a*1.e9/b
            stats[mode]=dict(ids=len(ids),requests=len(keys),tps=float(totals[mode][0]),
                al=float(c[0]/d[0]) if d[0] else None,acceptance=float(u[0]/w[0]) if w[0] else None,
                observed=Counter(values[k]['answer'] for k in keys),totals=total.tolist(),
                tps_by_trial=[float(z[0]*1.e9/z[1]) for z in data.sum(0)])
        for mode,tps in totals.items():
            for base in REF:
                y=100*(tps/totals[base]-1)
                stats[mode]['pct_vs_'+base]=[float(y[0]),*np.quantile(y[1:],[.025,.975]).tolist()]
        report[tag]=stats
    return report

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path)
    p.add_argument('--teacher',type=Path,default=ROOT/'.run/models/teacher')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--controls',nargs='*',default=[])
    p.add_argument('--protect-languages',action='store_true')
    p.add_argument('--candidates',nargs='+',required=True)
    a=p.parse_args()
    modes=[*REF,*a.controls,*a.candidates]
    if a.source:collect(a.source,a.out,modes,a.teacher)
    info,runs=read(a.out)
    assert len(set(modes))==len(modes)==len(runs) and set(modes)==set(runs)
    stats=metrics(runs)
    pin(a.out/'summary.json',dumps(stats))
    for lang in ['zh','zh-common']:
        for m in modes:
            d=stats[lang][m]
            print(lang,d['ids'],m,round(d['tps'],2),round(d['al'],4),np.round(d['pct_vs_original'],3))
    decision=ranking(info,runs,a.candidates,2000,a.protect_languages)
    proof=a.out/'decision.json'
    if not proof.exists():pin(proof,dumps(decision))
    print('platform differences',compare_decisions(decision,load(proof)))
    print('ranked',decision['ranking'])
if __name__=='__main__':main()
