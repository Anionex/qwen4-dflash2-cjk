"""Append a new checkpoint under its real name without altering the six-mode study."""
import argparse
from pathlib import Path
import subprocess

import bench
from bench_report import completed
from common import LOCK, atomic_json
from measure_panel import RECEIPT
from servers import server, check_files


NAME = 'Tiled9600'
WEIGHT = '0cce53cb7f633002eee65e2b2c382606040ce8eb29442c84b335adb34281bf9f'
CONFIG = '4dd6495fc03966f9696b1fbeefe54be7e34273cd7bf558cff2eea3953c534d74'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--draft', type=Path, required=True)
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--panel', choices=['primary', 'auxiliary'], required=True)
    a = p.parse_args()
    assert bench.sha(a.draft / 'model.safetensors') == WEIGHT
    assert bench.sha(a.draft / 'config.json') == CONFIG
    assert bench.sha(a.inputs / 'commitment.json') == RECEIPT
    lock = bench.load(a.inputs / 'commitment.json')
    assert lock['teacher'] == LOCK['teacher']['revision']
    spec = lock['panels'][a.panel]
    prompts = a.inputs / (a.panel + '.jsonl')
    assert bench.sha(prompts) == spec['sha256']
    scope = a.out / a.panel
    cfg = scope / 'servers' / (NAME + '.json')
    conf = server('candidate', a.draft, ctx=32768, width=8, prefill=-1, moe='auto', draft_backend='flashinfer')
    check_files(conf)
    cfg.parent.mkdir(parents=True, exist_ok=True)
    token = scope / NAME / 'diagnostic.json'
    token.parent.mkdir(parents=True, exist_ok=True)
    for f, obj in [(cfg, conf), (token, dict(panel=a.panel, inputs=RECEIPT, empty_compute_list=True,
                benchmark=bench.sha(Path(bench.__file__)), driver=bench.sha(Path(__file__))))]:
        if f.exists():
            assert bench.load(f) == obj
        else:
            if subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,used_gpu_memory',
                                        '--format=csv,noheader,nounits'], text=True).strip():
                raise RuntimeError('another GPU process is active')
            atomic_json(f, obj)
    folder = scope / NAME / 'greedy'
    if not (folder / 'complete.json').is_file():
        opts = bench.args_for(['--split', 'validation', '--mode', NAME, '--server', str(cfg),
            '--out', str(scope), '--prompts', str(prompts), '--phase', 'greedy', '--natural-eos',
            '--max-new-tokens', '128', '--repeats', '3', '--prewarm-contexts', 'auto'])
        opts.split = 'flores200_diagnostic'
        if subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,used_gpu_memory',
                                    '--format=csv,noheader,nounits'], text=True).strip():
            raise RuntimeError('another GPU process is active')
        bench.run(opts)
    manifest, rows = completed(folder)
    assert manifest['split'] == 'flores200_diagnostic' and manifest['prompts_sha256'] == spec['sha256']
    assert manifest['draft_sha256'] == WEIGHT and manifest['draft_config_sha256'] == CONFIG
    assert len(rows) == 3 * spec['rows'] and manifest['mode'] == NAME
    assert all(r['params'] == bench.params('greedy', 128, True) for r in rows.values())
    print('complete', a.panel, NAME, len(rows), flush=True)


if __name__ == '__main__':
    main()
