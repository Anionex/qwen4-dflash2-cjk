"""Resume an interrupted evaluation from complete, re-verified BF16 snapshots."""
import argparse
import json
from dataclasses import replace
from types import SimpleNamespace
from pathlib import Path
import experiment as e
import factor_data as fd
from long_schedule import evaluate
from train_data import holdout_records, checked_head
from safetensors import safe_open
from common import token_hash


def eval_bank(spec):
    """Read only the feature files actually used by the recorded validation panels."""
    base = e.D / spec['bank']
    m = e.read(base/'stage.json')
    ledgers = [(base/'train.jsonl',m['train']), (base/'valid.jsonl',m['valid'])]
    if spec['extra']:
        more = e.D / spec['extra']
        m['additional_training'] = e.read(more/'stage.json')
        ledgers.append((more/'train.jsonl',m['additional_training']['train']))
    records, indices = {}, {}
    rows = {}
    train, dev = [], []
    for path, proof in ledgers:
        assert e.sha(path) == proof['hash']
        for r,d in zip(holdout_records(path), map(json.loads,path.read_text().splitlines()), strict=True):
            assert r.id == d['id'] and r.id not in rows
            assert d['recipe'] == proof['recipe'] and d['bindings_sha256'] == e.BIND_SHA
            rows[r.id] = d
            records[r.id] = r
            indices[r.id] = path
            (train if path.name == 'train.jsonl' else dev).append(r.id)
    train = [i for i in train if i not in spec['cal']['rows']]
    m['unified_training_ids'] = fd.digest(train)
    assert m == spec['bank_receipt'] and len(dev) == 120
    fit = sorted(train, key=lambda x:fd.digest(['checktrain',x]))[:32]
    spec_features = e.draft_config().spec_config.target_features
    for i in fit+dev:
        r,d = records[i],rows[i]
        assert r.ids_hash == d['input_sha256'] and e.sha(r.path) == d['feature_sha256']
        with safe_open(r.path, framework='pt', device='cpu') as taps:
            assert token_hash(taps.get_tensor('input_ids').tolist()) == r.ids_hash
            head = checked_head(indices[i],d,taps.metadata(),r.ids_hash,r.length-r.supervised,
                                r.length,spec_features)
        records[i] = replace(r,head_path=head)
    return SimpleNamespace(train=train,dev=dev,meta=m,records=records,rows=rows)


def resume(tag):
    folder = e.D/'factor'/tag
    spec = e.read(folder/'protocol.json')
    assert spec['bank'] == 'stage2640-all' and spec['tag'] == tag
    assert spec['arms'] == ['B'] and spec['steps'] == max(spec['checkpoints'])
    for name, checksum in spec['code'].items():
        assert e.sha(Path(__file__).parent/name) == checksum, name
    assert fd.digest(e.read(folder/'schedule.json')) == spec['schedule']['sha256']
    final = e.read(folder/'B/final.json')
    assert final['identity'] == fd.digest(spec)
    assert final['log'] == e.sha(folder/'B/progress.jsonl')
    assert [v['step'] for v in final['checkpoints']] == spec['checkpoints']
    assert e.sha(e.BIND) == e.BIND_SHA
    bank = eval_bank(spec)
    assert bank.meta == spec['bank_receipt']
    evaluate(folder, spec, bank)
    print('complete', tag, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('tag')
    resume(parser.parse_args().tag)
