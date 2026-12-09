"""Matched schedules and actual IncoAI verification anchors for the capacity trial."""
import json, random, math, hashlib
from collections import Counter,defaultdict
from pathlib import Path
import torch
from safetensors import safe_open
import experiment as e
from train_data import index_records,cpu_batch,to_device

def digest(d):return hashlib.sha256(json.dumps(d,sort_keys=True,separators=(',',':')).encode()).hexdigest()
MIX={'zh':6,'ja':1,'ko':1,'en':1,'code':1}
class Bank:
    def __init__(self,path,verify=True):
        self.path=path
        self.rows={}
        self.records={}
        self.groups={}
        self.meta=e.read(path/'stage.json')
        assert self.meta['bindings']==e.BIND_SHA and self.meta['teacher']==e.LOCK['teacher']['revision']
        ledgers=[set(),set(),set()]
        for name in ('train','valid'):
            file=path/(name+'.jsonl')
            assert e.sha(file)==self.meta[name]['hash']
            rows=list(map(json.loads,file.read_text().splitlines()))
            records=index_records(file,e.draft_config(),soft=True,bindings_sha256=e.BIND_SHA)
            self.groups[name]=[]
            for r,d in zip(records,rows,strict=True):
                assert r.id==d['id'] and r.ids_hash==d['input_sha256'] and d['recipe']==self.meta[name]['recipe']
                for pool,k in zip(ledgers,['id','input_sha256','prompt_sha256'],strict=True):
                    assert d[k] not in pool
                    pool.add(d[k])
                assert r.path.parent.resolve()==(path/'taps').resolve()
                assert r.head_path.parent.resolve()==(path/'taps').resolve()
                if verify:assert e.sha(r.path)==d['feature_sha256']
                assert d['visits'] and all(0<=t[0]<r.supervised-1 for t in d['visits'])
                self.rows[r.id]=d
                self.records[r.id]=r
                self.groups[name].append(r.id)
        zh=[x for x in self.groups['train'] if self.rows[x]['lang']=='zh' and
            any(q[4] for q in self.rows[x]['visits'])]
        self.calibration=sorted(zh,key=lambda x:digest(['calibration',x]))[:4]
        assert len(self.calibration)==4
        self.train=[i for i in self.groups['train'] if i not in self.calibration]
        self.dev=self.groups['valid']

    def schedule(self,seed,steps,batch,anchors):
        rand=random.Random(seed)
        pools={k:[i for i in self.train if self.rows[i]['lang']==k] for k in MIX}
        assert all(pools.values())
        pending={k:[] for k in MIX}
        tokens=Counter()
        seen=Counter()
        visits=defaultdict(list)
        plan=[]
        for step in range(steps):
            update=[]
            for member in range(batch):
                k=min(MIX,key=lambda l:tokens[l]/MIX[l])
                if not pending[k]:
                    pending[k]=pools[k].copy()
                    rand.shuffle(pending[k])
                ident=pending[k].pop()
                d=self.rows[ident]
                eligible=list(range(len(d['visits'])))
                n=min(len(eligible),anchors)
                use=visits[ident]
                if not use:
                    use.extend(eligible)
                    rand.shuffle(use)
                take=use[:n]
                del use[:n]
                if len(take)<n:
                    more=list(set(eligible)-set(take))
                    rand.shuffle(more)
                    needed=n-len(take)
                    take+=more[:needed]
                    use.extend(more[needed:])
                    # The next visit must not repeat a position until the current cycle is exhausted.
                    assert len(set(take))==n
                krows=[d['visits'][j] for j in sorted(take)]
                slots=sum(min(7,d['assistant_tokens']-1-v[0]) for v in krows)
                tokens[k]+=slots
                seen[ident]+=1
                update.append(dict(id=ident,indices=sorted(take),slots=slots,focus=sum(t[4] for t in krows)))
            plan.append(update)
        info=dict(updates=len(plan),visits=sum(seen.values()),distinct_rows=len(seen),token_slots=dict(tokens),
                  focus=sum(v['focus'] for u in plan for v in u),anchors=sum(len(v['indices']) for u in plan for v in u),
                  sha256=digest(plan))
        return plan,info

    def pack(self,visits):
        rows=[self.records[v['id']] for v in visits]
        batch=cpu_batch(rows)
        width=max(len(v['indices']) for v in visits)
        loc=torch.zeros((len(visits),width),dtype=torch.long)
        keep=torch.zeros_like(loc,dtype=torch.bool)
        focus=torch.zeros_like(keep)
        conf=torch.zeros_like(loc,dtype=torch.float)
        for i,v in enumerate(visits):
            d=self.rows[v['id']]
            selected=[d['visits'][j] for j in v['indices']]
            n=len(selected)
            loc[i,:n]=torch.tensor([d['prompt_tokens']+s[0] for s in selected])
            keep[i,:n]=True
            focus[i,:n]=torch.tensor([bool(s[4]) for s in selected])
            conf[i,:n]=torch.tensor([s[1] for s in selected])
        batch.update(anchors=loc,anchor_keep=keep)
        return to_device(batch,'cuda'),focus.cuda(),conf.cuda()
    def cal_batch(self):
        return self.pack([dict(id=i,indices=list(range(min(24,len(self.rows[i]['visits'])))))
                          for i in self.calibration])
