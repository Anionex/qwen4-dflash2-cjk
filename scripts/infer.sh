#!/bin/bash
# The two patched inference kernels are isolated from feature collection.
set -euo pipefail
cd "$(dirname "$0")/.."
export SGLANG_SRC="$PWD/src/sglang-eval"
source scripts/env.sh
exec python scripts/infer.py "$@"
