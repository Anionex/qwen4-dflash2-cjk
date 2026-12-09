"""Validate the complete experiment and emit measurements only at real visible positions."""
import base64
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import bench
from common import LOCK, TAPS, read_rows, token_hash
from validation_prefix import digest
from design import make

LANG=('zh','en')
NATURAL=('rewrite','free')
TASKS=('copy',*NATURAL)
HAN=re.compile('[\u3400-\u9fff]')
LATIN=re.compile('[a-zA-Z]')

def need(x,why):
    if not x:raise ValueError(why)

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def load(p):
    return json.loads(Path(p).read_text())

def vocabulary():
    p=ROOT/'.run/models/teacher/tiktoken.model'
    need(sha(p)==LOCK['teacher']['files'][p.name]['sha256'],'tokenizer lock')
    return {int(i):base64.b64decode(w) for w,i in (x.split() for x in p.read_bytes().splitlines())}

def output_language(text):
    z=len(HAN.findall(text))
    e=len(LATIN.findall(text))
    if z>=4 and e<=max(8,z//2):return 'zh'
    if e>=12 and z<=max(2,e//20):return 'en'
    return 'mixed'

def verify_sources(root,label,uniform):
    folder=root/label
    recipe=load(folder/'recipe.json')
    f=recipe['fields']
    summary=load(folder/'summary.json')
    need(hashlib.sha256(json.dumps(f,sort_keys=True).encode()).hexdigest()==recipe['sha256']==summary['recipe'],'recipe hash')
    need(f['split']=='diagnostic' and f['schema']=='cross-greedy-v1','diagnostic only')
    need(f['teacher']==LOCK['teacher']['revision'] and f['draft_revision']==LOCK['incoai']['revision']
         and f['draft']['weights_sha256']==bench.locked_draft('incoai')[1] and f['tap_ids']==list(TAPS),'weight lock')
    need(f['writers']['capture.py']==sha(HERE/'capture.py'),'different capture program')
    need(f['engine']==load(root/'runtime.json') and f['sampling']['temperature']==0,'runtime')
    for k,h in summary['sha256'].items():
        need(sha(folder/(k+'.jsonl'))==h,'hash '+k)
    traces={}
    if uniform:
        d=load(folder/'uniform.json')
        need(d['recipe']==summary['recipe'] and d['weights']==f['draft']['weights_sha256'] and
             d['feature_sha256']==summary['sha256']['features'] and digest(d['rows'])==d['rows_sha256']
             and d['driver_sha256']==sha(HERE/'replay.py') and d['replay_sha256']==sha(ROOT/'scripts/validation_prefix.py'),'replay hash')
        traces={v['id']:v for v in d['rows']}
        need(len(traces)==summary['rows'],'incomplete prefix replay')
    return f,summary,traces

def process(r,q,t,vocab):
    ids=r['output_ids']
    prompt=r['prompt_ids']
    need(r['id']==q['id'] and len(ids)==q['output_tokens'] and token_hash(ids)==q['output_sha256']
         and token_hash(prompt)==q['prompt_sha256'] and token_hash(prompt+ids[:q['kept']])==q['input_sha256'],'response hash')
    need(q['meta'].get('reasoning_tokens') in (0,None) and q['first']==ids[0],'thinking or prefill')
    audit=bench.check_counts(dict(input_tokens=len(prompt),output_ids=ids,meta=q['meta'],params=r['sampling']),8)
    need(audit==q['counts'] and len(q['steps'])==audit['verify'],'engine audit')
    h=Counter(s['accepted'] for s in q['steps'])
    need(h==Counter(dict(enumerate(q['meta']['spec_correct_drafts_histogram']))),'histogram')
    text=b''.join(vocab.get(i,b'') for i in ids if i not in bench.EOS).decode('utf8','replace')
    language=output_language(text)
    base={k:r[k] for k in ('id','scene','scenario','input_lang','lang')}
    base.update(language_ok=language==r['lang'])
    request=dict(base,actual=language,stream=q['stream_lang'],tokens=len(ids),rounds=audit['verify'],
                 correct=q['meta']['spec_num_correct_drafts'],proposed=q['meta']['spec_num_proposed_drafts'],
                 at_cap=len(ids)==r['sampling']['max_new_tokens'] and ids[-1] not in bench.EOS,
                 exact_copy=text.strip()==r['expected'] if r['scenario']=='copy' else None,
                 first=sum(v for k,v in h.items() if k>=1),two=sum(v for k,v in h.items() if k>=2),
                 tail=audit['truncated_tail'],prompt_count=len(prompt))
    mask=bytes.fromhex(t['masks']) if t else b''
    if t:
        need(t['tokens']==q['kept'] and len(mask)==3*(q['kept']-1) and t['prompt_tokens']==len(prompt),'mask count')
    positions=[]
    past={ids[0]}
    pset=set(prompt)
    off=0
    check=Counter()
    for step in q['steps']:
        path=step['path']
        n=step['commit']
        need(step['offset']==off and n==step['accepted']+1 and 1<=n<=8 and len(path)==8 and ids[off]==path[0],'path')
        gold=path[1:n]+[step['bonus']]
        scores=step['scores']
        need(len(scores)==n and [x['target'] for x in scores]==gold,'teacher witness')
        for slot,m in enumerate(scores,1):
            j=off+slot
            need(m['margin']>=0 and 0<=m['entropy']<=math.log(248320)+1e-5 and 0<m['pmax']<=1.00001
                 and m['pmax']<=m['top16_mass']+1e-5 and m['top16_mass']<=1.00001,'invalid teacher stats')
            if slot<=7:
                c=m['candidate_ids']
                need(m['proposed']==path[slot] and m['hit']==(slot<n)==(m['target']==path[slot]),'path match')
                need(len(set(c))==len(c)==16 and path[slot] in c and (m['target'] in c)==m['covered'],'candidate mask')
                need(1<=m['draft_rank']<=m['rank_end']<=248320 and (m['draft_rank']<=16 or not m['covered'])
                     and (m['rank_end']>16 or m['covered']),'tie-aware rank')
                need(0<=m['overlap']<=1.00002 and -1e-4<=m['kl']<1000 and
                     0<=m['selector_overlap']<=m['candidate_mass']+1e-4 and m['candidate_mass']<=1.00002,'probabilities')
            if j>=len(ids):
                check['clipped']+=1
                continue
            need(ids[j]==m['target'] and j==len(positions)+1,'one teacher distribution per successor')
            piece=vocab.get(ids[j],b'').decode('utf8','replace')
            lex=bool((HAN if r['lang']=='zh' else LATIN).search(piece))
            seen=ids[j] in past or ids[j] in pset
            kind=('seen' if seen else 'novel') if lex else 'other'
            item=dict(base,slot=slot,j=j,lex=lex,seen=seen,kind=kind,token=ids[j],
                      in_prompt=ids[j] in pset,in_reply=ids[j] in past)
            item.update({k:x for k,x in m.items() if k!='candidate_ids'})
            if slot<=7:
                item['outside']=not item['covered']
                item['inside']=item['covered'] and not item['hit']
                item['recover']=item['hit'] and not item['first_raw']
                item['regress']=not item['hit'] and item['first_raw']
                item['top1_tie']=m['draft_rank']==1<m['rank_end']
                item['near_teacher']=m['chosen_target_rank']<=2
                item['regret']=m['pmax']-m['target_p_chosen']
                item['rank1_tie']=m['margin']==0
                item['absent_mass']=1-m['candidate_mass']
                item['outside_128']=m['draft_rank']>128
                check['visible_proposals']+=1
                check['selector_mismatch']+=int(not m['selector_match'])
            if t and j<q['kept']:
                a,b,c=[bool(k&1) for k in mask[3*(j-1):3*j]]
                item.update(uniform_hit=a,uniform_raw=b,uniform_covered=c,uniform_outside=not c,uniform_inside=c and not a)
                if slot==1:
                    check['aligned_first']+=1
                    check['pick_diff']+=int(m['hit']!=a)
                    check['coverage_diff']+=int(m['covered']!=c)
            past.add(ids[j])
            positions.append(item)
        off+=n
    need(len(positions)==len(ids)-1 and off+1==len(ids)+audit['truncated_tail'],'missing successors')
    return request,positions,check

def read_bank(root,label,vocab,uniform=True):
    f,summary,traces=verify_sources(root,label,uniform)
    folder=root/label
    task='main' if label.startswith('main') else 'repeat'
    expected={r['id']:r for r in make() if task=='main' or (r['scene']%3==1 and r['scenario']!='copy')}
    need(sha(root/(task+'.jsonl'))==f['prompts_sha256'],'prompt file')
    requests=[]; positions=[]; answers={}; checks=Counter()
    for r,q,plan in zip(read_rows(folder/'responses.jsonl'),read_rows(folder/'qa.jsonl'),f['plan'],strict=True):
        ident=r['id']
        need(ident in expected and all(r[k]==v for k,v in expected.pop(ident).items()),'changed scene '+ident)
        need(plan==[ident,token_hash(r['prompt_ids'])] and q['recipe']==summary['recipe']
            and r['teacher_revision']==f['teacher'] and r['sampling']==f['sampling'],'plan mismatch')
        req,pos,ck=process(r,q,traces.get(ident),vocab)
        requests.append(req);positions.extend(pos);checks.update(ck)
        answers[ident]=(r['output_ids'],pos)
    need(not expected and len(requests)==summary['rows'] and len(positions)+len(requests)==summary['output_tokens']
        and sum(r['rounds'] for r in requests)==summary['verified_blocks'],'incomplete bank')
    return requests,positions,answers,dict(checks),summary
