"""Record per-process wall time and whole-GPU memory in an exclusive run."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from common import atomic_json


def main():
    out = Path(sys.argv[1])
    command = sys.argv[2:]
    out.parent.mkdir(parents=True, exist_ok=True)
    if not command:
        raise ValueError("expected OUTPUT.json then a command")
    import pynvml as nv
    nv.nvmlInit()
    handle = nv.nvmlDeviceGetHandleByIndex(int(os.environ.get("MEASURE_PHYSICAL_GPU","0")))
    samples = out.with_suffix(".jsonl")
    peak, start, reads = 0, time.monotonic(), 0
    start_gpu = int(nv.nvmlDeviceGetMemoryInfo(handle).used)
    with samples.open("w") as log:
        process = subprocess.Popen(command)
        try:
            while process.poll() is None:
                used = int(nv.nvmlDeviceGetMemoryInfo(handle).used)
                peak = max(peak,used)
                util = nv.nvmlDeviceGetUtilizationRates(handle).gpu
                print(json.dumps([round(time.monotonic()-start,4),used,int(util)]),file=log,flush=True)
                reads += 1
                time.sleep(.2)
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=60)
            nv.nvmlShutdown()
            result = dict(command=command, wall_seconds=time.monotonic()-start, exit_code=process.returncode,
                          sampled_peak_gpu_bytes=peak, sample_interval_seconds=.2, samples=reads,
                          initial_gpu_bytes=start_gpu, scope="NVML whole physical GPU")
            atomic_json(out,result)
            print(json.dumps(result),flush=True)
    return process.returncode


if __name__=="__main__":
    raise SystemExit(main())
