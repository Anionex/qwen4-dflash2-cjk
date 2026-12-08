"""Fetch the locked, public checkpoints and verify every file before use."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import argparse, fcntl, hashlib, json, subprocess, time

MODELS = json.loads((Path(__file__).resolve().parents[1]/'configs/models.lock.json').read_text())


def valid(path, f):
    if not path.is_file() or path.stat().st_size != f['bytes']:
        return False
    with path.open('rb') as fp:
        if 'sha256' in f:
            return hashlib.file_digest(fp, 'sha256').hexdigest() == f['sha256']
        return hashlib.sha1(f"blob {f['bytes']}\0".encode() + fp.read()).hexdigest() == f['git']


def fetch(root, alias, key, mirror):
    lock = root / '.locks' / alias / (key + '.lock')
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        return _fetch(root, alias, key, mirror)


def _fetch(root, alias, key, mirror):
    m = MODELS[alias]
    dst = root / alias / key
    dst.parent.mkdir(parents=True, exist_ok=True)
    f = m['files'][key]
    if valid(dst, f):
        print(alias, key, 'already verified', flush=True)
        return
    if dst.exists():
        raise ValueError(f'refusing to overwrite unverified {dst}')
    tmp = dst.with_suffix(dst.suffix+'.part')
    upstream = f"{m['repo']}/resolve/{m['revision']}/{key}"
    urls = ['https://huggingface.co/'+upstream]
    if mirror:
        urls = ['https://hf-mirror.com/'+upstream] + urls
        if alias in ('teacher', 'original') and 'safetensors' in key:
            urls.insert(0, f"https://modelscope.cn/models/{m['repo']}/resolve/master/{key}")
    start = time.monotonic()
    print(alias, key, 'start', flush=True)
    for url in urls:
        if not valid(tmp, f):
            if tmp.is_file() and tmp.stat().st_size >= f['bytes']:
                tmp.rename(tmp.with_suffix(f'.bad-{time.time_ns()}'))
            for attempt in range(3):
                size = tmp.stat().st_size if tmp.exists() else 0
                print(alias, key, 'offset', size, 'attempt', attempt+1, flush=True)
                ret = subprocess.run(['curl','-fLsS','--connect-timeout','20',
                    '--max-time','10800','--speed-limit','4096','--speed-time','180',
                    '-C','-','-o',str(tmp),url], timeout=10900)
                if not ret.returncode or ret.returncode in (22, 33):
                    break
                time.sleep(3 * (attempt + 1))
            if ret.returncode:
                continue
        if valid(tmp, f):
            tmp.replace(dst)
            print(alias, key, 'verified', f['bytes'], round(time.monotonic()-start,2), flush=True)
            return
        print(alias, key, 'hash mismatch', flush=True)
        tmp.rename(tmp.with_suffix(f'.bad-{time.time_ns()}'))
    raise RuntimeError(f'no validated download for {alias}/{key}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('models', choices=list(MODELS), nargs='+')
    ap.add_argument('--root', type=Path, default=Path('models'))
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--mirror', action='store_true')
    args = ap.parse_args()
    files = [(a,k) for a in args.models for k in MODELS[a]['files']]
    files.sort(key=lambda i: -MODELS[i[0]]['files'][i[1]]['bytes'])
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        fs = [pool.submit(fetch, args.root, a, k, args.mirror) for a,k in files]
        for job in as_completed(fs):
            job.result()
    print('VERIFIED',len(files))
