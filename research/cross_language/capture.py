"""One isolated read-only DFlash2 diagnostic, instrumented only inside its own scheduler."""
import argparse
import json
import os
import uuid
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch

import bench
import live_capture as live
from block_parity import require
from common import LOCK, TAPS, atomic_json, prompt_ids, read_rows, token_hash, tokenizer
from continuation_audit import nonsealed

VOCAB = 248320


@torch.inference_mode()
def measure(worker, hidden, ids, proposed, teacher):
    """Teacher row j verifies proposal j+1 until the first mismatch. Row 7 is bonus only."""
    from sglang.srt.speculative.dflash_candidate_topk import _project_candidate_logits
    model = worker.draft_model
    h = hidden.reshape(8, -1)[1:].contiguous()
    cand = ids.long().reshape(7, 16)
    path = proposed.reshape(-1).long()
    require(teacher.shape == (8, VOCAB) and path.numel() == 8, f'logits {teacher.shape} or path {path.shape}')
    raw = _project_candidate_logits(h, model.lm_head, num_org=VOCAB, use_quant_head=False)
    q = model._transform_unary_logits(raw).float()
    t = teacher.float()
    ti = t.argmax(-1)
    y = ti[:7]
    def gather(a, i):
        return a.gather(1, i[:, None]).squeeze(1)
    tlp = torch.log_softmax(t, -1)
    qlp = torch.log_softmax(q, -1)
    tp = tlp.exp()
    qp = qlp.exp()
    tv, tk = t.topk(2, dim=-1)
    qv, qk = q.topk(2, dim=-1)
    unary = q.argmax(-1)
    best_wrong = torch.where(qk[:, 0] == y, qv[:, 1], qv[:, 0])
    target_unary = gather(q, y)
    onlist = (cand == y[:, None]).any(-1)
    # The selector only has support on 16 items. Rebuild its conditional row
    # along the real predecessor path, then compare to the actual emitted path.
    candidates = q.gather(-1, cand)
    lattice = model.candidate_selector.build_lattice(
        candidate_ids=cand[None], unary_logits=candidates[None],
        hidden_states=h[None], anchor_token_ids=path[:1])[0].float()
    matches = cand == path[1:,None]
    chosen_idx = matches.int().argmax(-1)
    prev = torch.cat((chosen_idx.new_zeros(1), chosen_idx[:-1])).long()
    scores = lattice[torch.arange(7,device=q.device),prev]
    sel_probs = scores.softmax(-1)
    same = gather(cand,scores.argmax(-1))==path[1:]
    sortscore = q.topk(16,-1).values
    tie_ok = (sortscore-candidates.sort(-1,descending=True).values).abs().amax(-1)
    require(bool(matches.any(-1).all()), 'selected token absent from recorded candidates')
    require(bool((tie_ok < 1e-4).all()), f'head did not reproduce native top16 values {tie_ok.tolist()}')
    # The same native teacher logits determine both the actual correction token and all summary statistics.
    teacher_cols = dict(target=ti, second=torch.where(tk[:,0]==ti,tk[:,1],tk[:,0]),
        margin=tv[:,0]-tv[:,1], entropy=-(tp*tlp).nan_to_num().sum(-1), pmax=gather(tp,ti),
        top16_mass=tp.topk(16,-1).values.sum(-1))
    proposal_cols = dict(draft_top=unary, draft_pmax=qp.amax(-1), draft_p_target=gather(qp,y),
        draft_margin=target_unary-best_wrong, draft_rank=(q>target_unary[:,None]).sum(-1)+1,
        rank_end=(q>=target_unary[:,None]).sum(-1), covered=onlist, first_raw=unary==y,
        target_p_chosen=gather(tp[:7],path[1:]), raw_target_gap=tv[:7,0]-gather(t[:7],unary),
        target_gap=tv[:7,0]-gather(t[:7],path[1:]), proposed=path[1:], hit=path[1:]==y,
        overlap=torch.minimum(tp[:7],qp).sum(-1),
        kl=(tp[:7]*(tlp[:7]-qlp)).nan_to_num().sum(-1),
        draft_entropy=-(qp*qlp).nan_to_num().sum(-1),
        selector_match=same, selector_overlap=torch.minimum(tp[:7].gather(1,cand),sel_probs).sum(-1),
        selector_target=(sel_probs*(cand==y[:,None])).sum(-1),
        candidate_mass=tp[:7].gather(1,cand).sum(-1),
        chosen_target_rank=(t[:7]>gather(t[:7],path[1:])[:,None]).sum(-1)+1)
    def pack(cols):
        data = torch.stack([x.double() for x in cols.values()],-1).cpu().tolist()
        return [{k:(bool(a) if x.dtype==torch.bool else float(a) if x.is_floating_point() else int(a))
                 for (k,x),a in zip(cols.items(),row,strict=True)} for row in data]
    result = pack(teacher_cols)
    for j, row in enumerate(pack(proposal_cols)):
        result[j].update(row)
        result[j]['candidate_ids'] = cand[j].tolist()
    return result


def instrument(worker, root, cap, signature):
    require(worker._fused_select is None and not worker.draft_model.shift_label, 'unexpected draft head')
    state = {}
    base = live.LiveTrace
    class Recorded(base):
        def __init__(self, *args):
            super().__init__(*args)
            state.clear()
            state.update(trace=self, scores=[])
        def save(self, emitted):
            require(len(state['scores'])==len(self.steps), 'one score capture per actual block required')
            for step, rows in zip(self.steps,state['scores'],strict=True):
                n=step['commit']
                rows=rows[:n]
                expected=step['path'][1:n]+[step['bonus']]
                require([x['target'] for x in rows]==expected, 'native teacher argmax does not match committed prefix')
                require(all(x['hit']==(j<n-1) for j,x in enumerate(rows) if j<7), 'incorrect proposal alignment')
                step['scores']=rows
            super().save(emitted)
    live.LiveTrace=Recorded
    live.install(worker,root,cap,signature)
    runner=worker.draft_model_runner
    forward=runner.forward
    lattice=worker.selector.build_lattice
    accept=worker._accept_block
    def on_lattice(**kw):
        if state.get('eager'):
            state['candidates']=kw['candidate_ids'][0].detach().clone()
        return lattice(**kw)
    def on_draft(batch,*args,**kwargs):
        state['eager']=True
        result=forward(batch,*args,**kwargs)
        trace=state.get('trace')
        if trace is not None and not trace.done:
            h=result.logits_output.hidden_states
            require(h is not None and h.shape[0]==8, 'missing full draft hidden')
            state['hidden']=h.detach().clone()
            if result.can_run_graph and worker._draft_sampler is not None:
                state['candidates']=worker._draft_sampler.candidate_out[0].detach().clone()
                state['eager']=False
        return result
    def on_accept(*args,**kw):
        trace=state.get('trace')
        if trace is not None and not trace.done:
            require(kw['next_token_logits'] is not None and kw['bs']==1, 'requires dense target logits and TP1')
            state['eager']=False
            require('candidates' in state, 'no candidate witness')
            state['scores'].append(measure(worker,state.pop('hidden'),state.pop('candidates'),
                kw['candidates'],kw['next_token_logits'].reshape(8,-1)))
        return accept(*args,**kw)
    worker.selector.build_lattice=on_lattice
    runner.forward=on_draft
    worker._accept_block=on_accept


def scheduler_entry(root, cap, signature, *args, **kwargs):
    from sglang.srt.managers import scheduler
    loop=scheduler.Scheduler.run_event_loop
    def instrumented(instance):
        instrument(instance.draft_worker,root,cap,signature)
        return loop(instance)
    scheduler.Scheduler.run_event_loop=instrumented
    return scheduler.run_scheduler_process(*args,**kwargs)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--prompts', type=Path, required=True)
    p.add_argument('--server', type=Path, required=True)
    p.add_argument('--cap', type=int, default=128)
    a=p.parse_args()
    out=nonsealed(a.out)
    out.mkdir(parents=True,exist_ok=True)
    import sglang
    from sglang.srt.entrypoints.engine import Engine
    server=nonsealed(a.server)
    cfg=SimpleNamespace(server=server,mode='incoai',context_length=bench.load(server)['context_length'])
    config,kind,weight,configsha=bench.configure(cfg,None)
    require(kind=='DFLASH' and bench.dflash_width(config)==8 and config['chunked_prefill_size']==-1, 'wrong runtime')
    target=Path(config['model_path'])
    tok=tokenizer(target)
    rows=list(read_rows(nonsealed(a.prompts)))
    require(rows and len({r['id'] for r in rows})==len(rows), 'empty/duplicate prompt IDs')
    for r in rows:
        require(r['source']=='cross-language-v1' and r['id'].startswith('diag-') and r['lang'] in ('zh','en'), 'unknown origin')
        r['prompt_ids']=prompt_ids(tok,r['prompt'])
        require(len(r['prompt_ids'])+a.cap+8<=config['context_length'], 'prompt overflow')
    settings=dict(bench.params('greedy',a.cap,natural=True),skip_special_tokens=False)
    sources=bench.engine_sources(sglang,require_dmtp=True,require_qsa=True)
    fields=dict(schema='cross-greedy-v1',split='diagnostic',teacher=LOCK['teacher']['revision'],
        draft=dict(weights_sha256=weight,config_sha256=configsha),tap_ids=list(TAPS),
        draft_revision=LOCK['incoai']['revision'],engine=config,sampling=settings,
        hardware=bench.hardware(sources),prompts_sha256=bench.sha(a.prompts),
        plan=[[r['id'],token_hash(r['prompt_ids'])] for r in rows],
        writers={Path(f).name:bench.sha(f) for f in (__file__,live.__file__,bench.__file__)})
    recipe=live.pin(out,fields)
    completed={}
    for i in range(len(rows)):
        if (out/'records'/f'{i:07d}.json').exists():completed[i]=live.receipt(out,i,recipe)
    if len(completed)<len(rows):
        bench.check_target(target,out)
        class DiagnosticEngine(Engine):
            run_scheduler_process_func=staticmethod(partial(scheduler_entry,str(out/'.incoming'),a.cap,recipe['sha256']))
        engine=DiagnosticEngine(**config)
        try:
            resolved,width=bench.inspect_engine(engine,config,kind)
            require(width==8 and resolved['chunked_prefill_size']==-1,'changed verification width or prefill')
            info=engine.get_server_info()
            for k in ['ple_offload_embedding','ple_offload_backend','port','mem_fraction_static']:
                resolved[k]=info.get(k)
            if (out/'resolved.json').exists():require(bench.load(out/'resolved.json')==resolved,'runtime changed')
            else:atomic_json(out/'resolved.json',resolved)
            for i,r in enumerate(rows):
                if i in completed:continue
                rid=uuid.uuid4().hex
                with bench.deadline(160):
                    reply=engine.generate(input_ids=list(r['prompt_ids']),sampling_params=dict(settings),rid=rid)
                rec=live.ingest(out,i,recipe,r,reply,rid,tok)
                completed[i]=rec
                q=rec['qa']
                print(json.dumps(dict(i=i+1,total=len(rows),id=r['id'],tokens=q['output_tokens'],
                    steps=len(q['steps']),language=q['stream_lang'])),flush=True)
        finally:
            engine.shutdown()
    summary=live.export(out,recipe,[completed[i] for i in range(len(rows))])
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    main()
