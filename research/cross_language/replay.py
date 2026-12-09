"""Replay a frozen draft on *every* live prefix. Performs inference only."""
from pathlib import Path
import sys
import torch
from common import LOCK, read_rows, atomic_json
from continuation_audit import nonsealed
from convert import sha, draft_config
from train import materialize
from train_data import index_records, to_device, cpu_batch
import validation_prefix as vp
import bench

@torch.no_grad()
def replay(root):
    out=nonsealed(root)
    meta=bench.load(out/'recipe.json')
    assert meta['fields']['split']=='diagnostic' and meta['fields']['schema']=='cross-greedy-v1'
    doc=bench.load(out/'summary.json')
    index=out/'features.jsonl'
    assert sha(index)==doc['sha256']['features']
    assert meta['fields']['teacher']==LOCK['teacher']['revision'] and meta['sha256']==doc['recipe']
    folder=Path('models/incoai')
    bindings=Path('work/bindings.safetensors')
    assert sha(folder/'model.safetensors')==bench.locked_draft('incoai')[1]==meta['fields']['draft']['weights_sha256']
    assert sha(bindings)=='86105f5ae1d542232444f42e3f45e75a705643c535207522b62461dca759a2db'
    records=index_records(index,draft_config())
    assert len(records)==doc['usable']==doc['rows']
    witnesses={}
    for i in range(len(records)):
        rec=bench.load(out/'records'/f'{i:07d}.json')
        assert vp.digest(rec['data'])==rec['sha256']
        feat=rec['data']['feature']
        witnesses[feat['index']['id']]=feat['sha256']
    model=materialize(folder,bindings,'sdpa','cuda').eval()
    rows=[]
    for i,r in enumerate(records):
        assert sha(r.path)==witnesses[r.id]
        batch=to_device(cpu_batch([r]),'cuda')
        rows.append(vp.trace_row(model,r,batch,32))
        if not i%48:print(i+1,'/',len(records),flush=True)
    meta2=dict(recipe=doc['recipe'],feature_sha256=sha(index),bindings_sha256=sha(bindings),
               replay_sha256=sha(Path(vp.__file__)),driver_sha256=sha(Path(__file__)),chunk=32,
               weights=meta['fields']['draft']['weights_sha256'],rows=rows,rows_sha256=vp.digest(rows))
    atomic_json(out/'uniform.json',meta2)
    print('Saved',len(rows),'validated traces',meta2['rows_sha256'],flush=True)

if __name__=='__main__':
    for bank in sys.argv[1:]:replay(Path(bank))
