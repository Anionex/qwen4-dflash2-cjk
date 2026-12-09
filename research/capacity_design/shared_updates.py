"""Test transfer of same-schedule updates across two public initializations."""
from pathlib import Path
import argparse
import torch

import experiment as e
from factor_data import Bank, digest
from factor_eval import assess, restore
from module_mix import group, GROUPS
from probe_bank import lexicon
from train import materialize


NAMES = ['tile_control', 'middle', 'common', 'agreement', 'common_150', 'tile_150', 'other_delta']


def merge(which, i, r, it, rt):
    # Do all arithmetic in float32 and round only once at the end.
    if which == 'tile_control':
        return it
    if which == 'middle':
        return (it + rt) * .5
    x, y = it - i, rt - r
    if which == 'other_delta':
        return i + y
    if which == 'tile_150':
        return i + 1.5 * x
    if which == 'agreement':
        return i + torch.where(x * y > 0, (x + y) * .5, 0.)
    if which not in ('common', 'common_150'):
        raise ValueError(which)
    return i + (.5 if which == 'common' else .75) * (x + y)


def geometry(states):
    groups = {name: [0.] * 6 for name in GROUPS}
    for key in states[0]:
        i, r, it, rt = (s[key].float().flatten() for s in states)
        x, y = it - i, rt - r
        stats = [x.numel(), x.dot(x).item(), y.dot(y).item(), x.dot(y).item(),
                 int((x*y > 0).sum()), int(((x != 0) | (y != 0)).sum())]
        label = GROUPS[group(key)]
        groups[label] = [a + b for a, b in zip(groups[label], stats, strict=True)]
    return groups


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(exist_ok=False)
    roots = [e.D / 'factor' / ('full9600-' + k) for k in ('tile', 'radix')]
    specs = [e.read(z / 'protocol.json') for z in roots]
    assert specs[1]['matched_full'] == digest(specs[0])
    assert specs[1]['initialization'] == 'original'
    assert all(digest(e.read(r / 'schedule.json')) == s['schedule']['sha256'] == specs[0]['schedule']['sha256']
               for r, s in zip(roots, specs, strict=True))
    bank = Bank(e.D / 'stage2640-all')
    assert all(s['bank_receipt']['valid'] == bank.meta['valid'] for s in specs)
    assert len(bank.dev) == 120
    original = Path('models/original')
    assert e.sha(original / 'model.safetensors') == e.bench.locked_draft('original')[1]
    model = e.model_base()
    source = materialize(original, e.BIND, 'sdpa', 'cuda').eval().requires_grad_(False)
    trained = [restore(r, 'B', 9600, s) for r, s in zip(roots, specs, strict=True)]
    states = [{k: v.detach().clone() for k, v in model.state_dict().items()}, source.state_dict(),
              *[m.state_dict() for m, _ in trained]]
    assert len(states[0]) == 81 and sum(v.numel() for v in states[0].values()) == 395158784
    assert all(s.keys() == states[0].keys() for s in states)
    assert all(v.dtype == torch.bfloat16 for s in states for v in s.values())
    protocol = dict(writer=e.sha(Path(__file__)), methods=NAMES, schedule=specs[0]['schedule']['sha256'],
                    training=[digest(p) for p in specs], trained=[v['sha256'] for m, v in trained],
                    starts=[e.bench.locked_draft(n)[1] for n in ('incoai', 'original')],
                    teacher=e.LOCK['teacher']['revision'], bank=bank.meta['valid'], groups=geometry(states),
                    columns=['elements', 'x2', 'y2', 'xy', 'same_nonzero_sign', 'changed_either'],
                    references={k: e.sha(Path(__file__).with_name(k)) for k in ('module_mix.py', 'factor_eval.py')})
    e.atomic_json(args.out / 'protocol.json', protocol)
    print('protocol', digest(protocol), flush=True)
    lex = lexicon().tolist()
    prior = e.read(roots[0] / 'evaluation/B-9600-dev.json')
    assert prior['sha256'] == digest(prior['rows']) and prior['checkpoint'] == protocol['trained'][0]
    for name in NAMES:
        state = {k: merge(name, *(s[k].float() for s in states)).bfloat16() for k in states[0]}
        model.load_state_dict(state, strict=True)
        assert all(torch.equal(w, state[k]) for k, w in model.state_dict().items())
        meta = dict(protocol=digest(protocol), method=name, cohort='dev')
        result = assess(model, bank, bank.dev, lex, args.out / (name + '.json'), meta)
        if name == 'tile_control':
            assert result['rows'] == prior['rows']
        calls = sum(d['counts']['checks'] for d in result['rows'] if d['response'] == 'zh')
        print('actual_zh', name, calls, flush=True)
    print('complete', flush=True)


if __name__ == '__main__':
    main()
