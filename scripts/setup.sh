#!/bin/bash
# CUDA 13.0, CPython 3.12, x86_64 Linux. Run from the project root.
set -euo pipefail
cd "$(dirname "$0")/.."
export UV_CACHE_DIR="$PWD/.uv-cache"
mkdir -p src env
checkout() {
    local remote="$1" dest="$2" rev="$3"
    if [[ ! -e "$dest" ]]; then
        git init -q "$dest"
        git -C "$dest" remote add origin "$remote"
        git -C "$dest" fetch --depth=1 origin "$rev"
        git -C "$dest" checkout -q --detach "$rev"
    fi
    [[ "$(git -C "$dest" rev-parse HEAD)" == "$rev" ]]
}
checkout https://github.com/sgl-project/SpecForge.git src/SpecForge daeb05c5538010166febac668a4d0370effa4599
checkout https://github.com/sgl-project/sglang.git src/sglang 3d4f0658d19e0db14c20b03f120ba74be814f361
if [[ ! -x env/train/bin/python ]]; then uv venv --python 3.12 env/train;fi
uv pip install --python env/train/bin/python --no-deps -r configs/requirements-linux.txt
uv pip check --python env/train/bin/python
source scripts/env.sh
python scripts/patch_sglang.py src/sglang
python scripts/fetch.py teacher original incoai dmtp tc onpolicy be --workers 6 "$@"
python scripts/runtime_check.py work/runtime.json
