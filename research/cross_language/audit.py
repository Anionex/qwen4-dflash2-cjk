"""Independently verify a downloaded diagnostic bank, including each tensor file."""
import argparse
from collections import Counter
import json
import struct
from pathlib import Path
import records as R
from common import atomic_json, token_hash

def audit(folder):
    meta=R.load(folder/'recipe.json')
    summary=R.load(folder/'summary.json')
    for k,h in summary['sha256'].items():
        R.need(R.sha(folder/(k+'.jsonl'))==h,k)
    count=Counter()
    fingerprints=[]
    for i,(p,answer,q,idx) in enumerate(zip(meta['fields']['plan'],R.read_rows(folder/'responses.jsonl'),
                                           R.read_rows(folder/'qa.jsonl'),R.read_rows(folder/'features.jsonl'),strict=True)):
        receipt=R.load(folder/'records'/f'{i:07d}.json')
        rec=receipt['data']
        R.need(receipt['sha256']==R.digest(rec) and rec['response']==answer and rec['qa']==q and rec['feature']['index']==idx,'changed exports')
        R.need(p==[answer['id'],q['prompt_sha256']] and answer['id']==idx['id'],'plan does not match')
        f=folder/idx['path']
        R.need(f.parent==folder/'taps' and f.name==q['input_sha256']+'.safetensors','unexpected path')
        R.need(R.sha(f)==rec['feature']['sha256'],'tap checksum '+str(f))
        with f.open('rb') as fp:
            length=struct.unpack('<Q',fp.read(8))[0]
            header=json.loads(fp.read(length))
            def ints(key):
                info=header[key]
                start,end=info['data_offsets']
                R.need(info['dtype']=='I64' and info['shape']==[idx['tokens']],'invalid integer tensor')
                fp.seek(8+length+start)
                return list(struct.unpack('<'+str(idx['tokens'])+'q',fp.read(end-start)))
            ids=answer['prompt_ids']+answer['output_ids'][:q['kept']]
            R.need(ints('input_ids')==ids and token_hash(ids)==q['input_sha256'],'changed tokens')
            R.need(ints('positions')==list(range(len(ids))) and ints('loss_mask')==[0]*len(answer['prompt_ids'])+[1]*q['kept'],'misaligned')
            R.need(header['hidden_states']['shape']==[len(ids),10240] and header['hidden_states']['dtype']=='BF16','features')
            R.need(header['__metadata__']['recipe']==summary['recipe'] and header['__metadata__']['teacher']==meta['fields']['teacher'],'tap provenance')
        fingerprints.append([p[0],receipt['sha256'],rec['feature']['sha256']])
        count['files']+=1
        count['bytes']+=f.stat().st_size
        count['aligned_tokens']+=len(ids)
        count['aligned_output_tokens']+=q['kept']
    R.need(count['files']==summary['rows'] and count['aligned_output_tokens']==summary['assistant_tokens'],'bank incomplete')
    return dict(count,receipt_digest=R.digest(fingerprints),recipe=summary['recipe'])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('labels',nargs='+')
    a=p.parse_args()
    result={l:audit(a.root/l) for l in a.labels}
    atomic_json(a.root/'local_integrity.json',result)
    print(json.dumps(result))
