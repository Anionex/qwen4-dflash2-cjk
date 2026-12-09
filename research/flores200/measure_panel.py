"""Use the regular fixed-engine harness with a separately named, input-locked split."""
import argparse,json,subprocess,sys
from pathlib import Path
import bench
from bench_report import completed
from common import LOCK,atomic_json
from servers import server,check_files

RECEIPT='2a48629ffffe8280d910499d231e3973af3070eb5e86c474f999e59b4157b997'
CUSTOM={'Window1600':'c4c168c10441db0a365de3bf99b25fbd0635d6c8afe6748cd52eee37a5dc8389',
        'Window4800':'042d87dd95ea157ba49caecc1c31a59fe59da7ea98c2181e9123b2f0cfc28924',
        'MixEarly':'10e4fecdb3b8355d669fb64d0191fdde8ea1404f5ece6c6aae30ce24ba010c44'}
MODES=['ar','original','incoai','Window1600','MixEarly','Window4800']

def run(a):
    assert bench.sha(a.inputs/'commitment.json')==RECEIPT
    source=bench.load(a.inputs/'commitment.json')
    assert source['teacher']==LOCK['teacher']['revision']
    spec=source['panels'][a.panel]
    prompts=a.inputs/(a.panel+'.jsonl')
    assert bench.sha(prompts)==spec['sha256']
    scope=a.out/a.panel
    cfg=scope/'servers'/(a.mode+'.json')
    folder=scope/a.mode/'greedy'
    mode=a.mode
    path=None
    if mode in CUSTOM:
        path={'Window1600':a.window,'MixEarly':a.mix,'Window4800':a.longer}[mode]
        assert bench.sha(path/'model.safetensors')==CUSTOM[mode]
        mode='candidate'
    conf=server(mode,path,ctx=32768,width=8,prefill=-1,moe='auto',draft_backend='flashinfer')
    check_files(conf)
    cfg.parent.mkdir(exist_ok=True,parents=True)
    if cfg.exists():assert bench.load(cfg)==conf
    else:atomic_json(cfg,conf)
    if not (folder/'complete.json').exists():
        commands=['--split','validation','--mode',a.mode,'--server',str(cfg),'--out',str(scope),
            '--prompts',str(prompts),'--phase','greedy','--natural-eos','--max-new-tokens','128',
            '--repeats','3','--prewarm-contexts','auto']
        opts=bench.args_for(commands)
        opts.split='flores200_diagnostic'
        # Record the preflight before importing or initializing the GPU engine.
        before=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory',
                            '--format=csv,noheader,nounits'],text=True).strip()
        if before:raise RuntimeError('GPU already occupied by another compute process')
        token=scope/a.mode/'diagnostic.json'
        token.parent.mkdir(exist_ok=True,parents=True)
        meta=dict(panel=a.panel,inputs=RECEIPT,empty_compute_list=True,
                  benchmark=bench.sha(Path(bench.__file__)),driver=bench.sha(Path(__file__)))
        if token.exists():assert bench.load(token)==meta
        else:atomic_json(token,meta)
        bench.run(opts)
    m,rows=completed(folder)
    assert m['split']=='flores200_diagnostic' and m['prompts_sha256']==spec['sha256']
    assert len(rows)==3*spec['rows'] and m['mode']==a.mode
    assert all(r['params']==bench.params('greedy',128,True) for r in rows.values())
    print('complete',a.panel,a.mode,len(rows),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['window','mix','longer','inputs','out']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--panel',choices=['primary','auxiliary'],required=True)
    p.add_argument('--mode',choices=MODES,required=True)
    run(p.parse_args())
