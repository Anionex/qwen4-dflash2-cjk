"""Replay deployed drafts at the 31,904 fixed diagnostic starts, off the timing path."""
import argparse
import gc
from pathlib import Path

import numpy as np
import torch

import cross_metrics as cm
import experiment as e
from train import materialize


LAYOUT = '5ace47f9034c35e18dde74f1a669e13403d782f018c63c3941f2a2692259be7d'


def draft(name):
    if name in ('original', 'incoai'):
        root = Path('models') / name
        _, weights, _ = e.bench.locked_draft(name)
    else:
        folder = e.D / 'exports' / name
        root = folder / 'serving'
        receipt = e.read(folder / 'roundtrip.json')
        assert receipt['bitwise_equal'] and receipt['config_differences'] == {}
        assert e.read(folder / 'origin.json')['target'] == e.LOCK['teacher']['revision']
        weights = receipt['export_sha256']
    timed = e.read(e.D / 'screen03' / name / 'greedy/manifest.json')
    assert timed['split'] == 'validation' and timed['target'] == e.LOCK['teacher']['revision']
    assert e.sha(root / 'model.safetensors') == weights == timed['draft_sha256']
    assert e.sha(root / 'config.json') == timed['draft_config_sha256']
    return root, weights


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', default='cross-final01')
    p.add_argument('--include-radix', action='store_true')
    args = p.parse_args()
    names = ['incoai', 'original', 'Context1600', 'Tiled9600']
    if args.include_radix:
        names.append('RadixLong')
    old = e.D / 'cross-results'
    assert e.sha(old / 'layout.json') == LAYOUT and e.sha(e.BIND) == e.BIND_SHA
    spec = e.read(old / 'layout.json')
    assert spec['script'] == e.sha(Path(cm.__file__)) and spec['batch'] == 6
    assert spec['recipe'] == e.sha(cm.HOME / 'recipe.json')
    rows = cm.load_rows()
    assert spec['rows'] == [d for _, d in rows]
    meta = e.read(old / 'base.json')
    assert meta['config']['layout'] == LAYOUT and meta['sha'] == e.sha(old / 'base.npz')
    ref = np.load(old / 'base.npz')['values']
    assert ref.shape == (31904, 8)
    out = e.D / args.output
    out.mkdir(exist_ok=False)
    parts = [rows[i:i + 6] for i in range(0, len(rows), 6)]
    batches = [(cm.pack(part), part) for part in parts]
    checks = {}
    for name in names:
        root, weights = draft(name)
        model = materialize(root, e.BIND, 'sdpa', 'cuda').eval().requires_grad_(False)
        config = dict(layout=LAYOUT, weights=weights, driver=e.sha(Path(__file__)),
                      config_sha256=e.sha(root / 'config.json'), binding=e.BIND_SHA,
                      teacher=e.LOCK['teacher']['revision'])
        result = cm.evaluate(model, rows, batches, out / name, config)
        a = np.load(out / (name + '.npz'))['values']
        assert a.shape == ref.shape and np.array_equal(a[:, 4], ref[:, 4])
        assert np.max(abs(a[:, 3] - ref[:, 3])) < 3e-5
        if name == 'incoai':
            assert weights == meta['config']['weights']
            changes = (a != ref).sum(0).tolist()
            print('baseline changes by column', changes, flush=True)
        checks[name] = result['sha']
        del model
        gc.collect()
        torch.cuda.empty_cache()
    e.atomic_json(out / 'complete.json', dict(layout=LAYOUT, checks=checks,
                  base=meta['sha'], baseline_changes=changes, driver=e.sha(Path(__file__))))


if __name__ == '__main__':
    main()
