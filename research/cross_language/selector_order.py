"""Offline ranks before/after the selector at actual starts, forcing native top-16 IDs."""
from pathlib import Path
import sys
import torch
from common import atomic_json, read_rows
from continuation_audit import nonsealed
from convert import draft_config, sha
from train import materialize
from train_data import index_records, cpu_batch, to_device
from specforge.algorithms.objectives.inputs import prepare_blocks
from validation_prefix import digest
import bench

@torch.no_grad()
def run(root):
    d=nonsealed(root)
    recipe=bench.load(d/'recipe.json')
    trace=bench.load(d/'uniform.json')
    assert trace['recipe']==recipe['sha256'] and recipe['fields']['split']=='diagnostic'
    assert trace['bindings_sha256']==sha(Path('work/bindings.safetensors'))
    assert trace['weights']==bench.locked_draft('incoai')[1]==sha(Path('models/incoai/model.safetensors'))
    assert trace['feature_sha256']==sha(d/'features.jsonl')
    model=materialize(Path('models/incoai'),Path('work/bindings.safetensors'),'sdpa','cuda').eval()
    rows=[]
    for rec,q in zip(index_records(d/'features.jsonl',draft_config()),read_rows(d/'qa.jsonl'),strict=True):
        assert rec.id==q['id']
        batch=to_device(cpu_batch([rec]),'cuda')
        steps=[s for s in q['steps'] if s['offset']+1<q['kept']]
        result=[]
        for start in range(0,len(steps),32):
            part=steps[start:start+32]
            anchors=torch.tensor([rec.length-rec.supervised+s['offset'] for s in part],device='cuda')
            local=dict(batch,anchors=anchors[None],anchor_keep=torch.ones_like(anchors[None],dtype=torch.bool))
            blocks=prepare_blocks(model.config.draft,local)
            out=model(blocks.input_ids,batch['hidden_states'],blocks.layer_inputs,output_logits=False)
            hidden=out.hidden_states.reshape(len(part),8,-1)[:,1:2]
            ids=torch.tensor([s['scores'][0]['candidate_ids'] for s in part],device='cuda')
            y=torch.tensor([s['scores'][0]['target'] for s in part],device='cuda')
            anchor=blocks.input_ids.view(-1,8)[:,0]
            assert anchor.tolist()==[s['path'][0] for s in part]
            assert blocks.labels[0,:,1].tolist()==y.tolist()
            raw=model.compute_logits(hidden)[:,0].gather(1,ids)
            adjusted=model.candidate_selector.score_candidates(candidate_ids=ids,unary_logits=raw,
                hidden_states=hidden[:,0],predecessor_ids=anchor)
            on=ids==y[:,None]
            present=on.any(1)
            def measure(scores):
                value=scores.masked_fill(~on,-torch.inf).amax(1)
                rank=(scores>value[:,None]).sum(1)+1
                pred=ids.gather(1,scores.argmax(1,keepdim=True)).flatten()
                return torch.where(present,rank,0),pred
            before,p0=measure(raw)
            after,p1=measure(adjusted)
            result.extend(torch.stack((before,after,p0,p1),1).tolist())
        rows.append(dict(id=rec.id,values=result))
    atomic_json(d/'ranks.json',dict(recipe=trace['recipe'],columns=['before','after','raw_token','adjusted_token'],
        zero='not in native candidates',sha256=sha(Path(__file__)),rows=rows,rows_sha256=digest(rows)))
    print(len(rows),'completed',digest(rows))

if __name__=='__main__':
    for folder in sys.argv[1:]:run(Path(folder))
