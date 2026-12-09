"""Validate the original request ledger, then export timings without recoverable text."""
import argparse, json, sys, collections
from pathlib import Path
from prepare import EXPECTED,PANELS,ROOT,sha,pin
from bench import params,locked_draft
from bench_report import completed
from common import LOCK,token_hash,tokenizer,prompt_ids,read_rows
from data_audit import languages
from measure_panel import MODES,RECEIPT,CUSTOM

DICTIONARIES={'ST':'9207708da9f2e2a248f39c457b2fccad26ec42e7efaf47a860e6900464f4cac5',
              'TS':'6b5a0a799bea2bb22c001f635eaa3fc2904310f0c08addbff275477a80ecf09a'}
def script_sets():
    import opencc
    d=Path(opencc.__file__).parent/'dictionary'
    tables=[]
    for key,h in DICTIONARIES.items():
        f=d/(key+'Characters.txt')
        assert sha(f.read_bytes())==h
        fields=[x.split() for x in f.read_text().splitlines() if x.strip() and not x.startswith('#')]
        tables.append({r[0] for r in fields if len(r)>1 and r[0] not in r[1:]})
    s,t=tables
    return s-t,t-s

def label(text,script):
    raw,response,thinking,kind=languages(text)
    visible=text.rsplit('</think>',1)[-1]
    simp,trad=[sum(ch in group for ch in visible) for group in script]
    lang=response
    if response=='zh':
        lang='zh-Hans' if simp>trad else 'zh-Hant' if trad>simp else 'zh-unspecified'
    return dict(stream=raw,answer=response,thinking=thinking,marker=kind,
                observed=lang,simplified_chars=simp,traditional_chars=trad)

def certify(meta,rows,mode,plan,expected):
    assert meta['mode']==mode and meta['phase']=='greedy' and meta['stopping']=='natural_eos_or_cap'
    assert meta['split']=='flores200_diagnostic' and meta['prompts_sha256']==plan['sha256']
    assert meta['target']==LOCK['teacher']['revision'] and meta['freeze'] is None
    assert meta['width']==(0 if mode=='ar' else 8)
    if mode!='ar':
        target=CUSTOM[mode] if mode in CUSTOM else locked_draft(mode)[1]
        assert meta['draft_sha256']==target
    else:assert meta['draft_sha256'] is None
    fixed=dict(context_length=32768,max_running_requests=1,disable_radix_cache=True,random_seed=42,
           tp_size=1,dtype='bfloat16',kv_cache_dtype='bf16',attention_backend='triton',
           chunked_prefill_size=-1,max_total_tokens=65536,moe_runner_backend='auto')
    assert all(meta['resolved'][k]==v for k,v in fixed.items())
    assert set(rows)=={(ident,i) for ident in expected for i in range(3)}
    assert len({r['session'] for r in rows.values()})==1
    for (ident,t),r in rows.items():
        assert r['lang']==expected[ident][0] and r['prompt_sha256']==expected[ident][1]
        assert r['params']==params('greedy',128,True)

def extract(root,mode,expected,tok,script,plan):
    path=root/mode
    meta,rows=completed(path/'greedy')
    certify(meta,rows,mode,plan,expected)
    diagnostic=json.loads((path/'diagnostic.json').read_bytes())
    assert diagnostic['inputs']==RECEIPT and diagnostic['empty_compute_list']
    assert sha((root/'servers'/(mode+'.json')).read_bytes())==meta['server_json_sha256']
    evidence=dict(manifest=meta,driver=diagnostic,raw_sha256=sha((path/'greedy/raw.jsonl').read_bytes()),
             completion_sha256=sha((path/'greedy/complete.json').read_bytes()))
    out=[]
    for (ident,t),r in sorted(rows.items()):
        m=r['meta']
        text=tok.decode(r['output_ids'],skip_special_tokens=False)
        y=label(text,script)
        out.append(dict(mode=mode,id=ident,sentence=int(ident.split('-')[1]),trial=t,lang=r['lang'],
            output_sha256=token_hash(r['output_ids']),output_tokens=len(r['output_ids']),input_tokens=r['input_tokens'],
            prompt_sha256=r['prompt_sha256'],elapsed_ns=r['elapsed_ns'],seq=r['seq'],finish=m['finish_reason']['type'],
            verifies=r['audit']['verify'],accepted=m.get('spec_num_correct_drafts',0),
            proposed=m.get('spec_num_proposed_drafts',0),tail=r['audit']['truncated_tail'],
            histogram=m.get('spec_correct_drafts_histogram',[]),**y))
    return evidence,out

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--panel',choices=list(PANELS),required=True)
    p.add_argument('--teacher',type=Path,default=ROOT/'.run/models/teacher')
    p.add_argument('--out',type=Path,default=ROOT/'evidence/flores200')
    p.add_argument('--inputs',type=Path,default=ROOT/'.run/flores/panel')
    a=p.parse_args()
    receipt=a.inputs/'commitment.json'
    assert sha(receipt.read_bytes())==RECEIPT
    config=json.loads(receipt.read_bytes())
    plan=config['panels'][a.panel]
    inputs=a.inputs/(a.panel+'.jsonl')
    assert sha(inputs.read_bytes())==plan['sha256']
    tok=tokenizer(a.teacher)
    script=script_sets()
    expected={}
    for r in read_rows(inputs):
        ident=r['id']
        n=int(ident.split('-')[1])
        lang=r['lang']
        h=token_hash(prompt_ids(tok,r['prompt']))
        assert h==r['prompt_sha256']==plan['per_language'][lang]['prompt_hashes'][n-1]
        assert ident==f'flores200-{n:04}-{EXPECTED[lang]}' and 1<=n<=100
        expected[ident]=(lang,h)
    assert len(expected)==plan['rows']
    output=[]
    metadata={}
    for mode in MODES:
        info,entries=extract(a.root/a.panel,mode,expected,tok,script,plan)
        metadata[mode]=info
        output.extend(entries)
        labels=collections.Counter((r['lang'],r['observed']) for r in entries)
        print(a.panel,mode,len(entries),dict(labels),flush=True)
    for k in ('hardware','schedule_sha256','prewarm','seed_policy','phase','stopping','requests'):
        assert all(metadata[mode]['manifest'][k]==metadata['ar']['manifest'][k] for mode in MODES),k
    reference=metadata['original']['manifest']['resolved']
    for mode in MODES:
        actual=metadata[mode]['manifest']['resolved']
        assert all(v==actual[k] for k,v in reference.items()
             if mode!='ar' or not k.startswith('speculative_')),(mode,actual)
    dest=a.out/a.panel
    table=''.join(json.dumps(r,sort_keys=True,separators=(',',':'))+'\n' for r in output).encode()
    report=dict(modes=metadata,rows=len(output),table_sha256=sha(table),receipt=RECEIPT,panel=a.panel,
             dictionaries=DICTIONARIES,detector=sha((ROOT/'scripts/data_audit.py').read_bytes()),
             export=sha(Path(__file__).read_bytes()))
    pin(dest/'trials.jsonl',table)
    pin(dest/'measurements.json',(json.dumps(report,indent=2,sort_keys=True)+'\n').encode())

if __name__=='__main__':main()
