#!/bin/bash
# Separate one-pass sensitivity check, run after the primary three-pass study.
set -euo pipefail
cd "$(dirname "$0")/.."
export SGLANG_SRC="${SGLANG_SRC:-$PWD/src/sglang-eval}"
source scripts/env.sh
candidate=${1:?frozen candidate directory}
panel=${2:?assembled independent panel directory}
out=${3:?separate output directory}
test ! -e "$out/ar"
test ! -e "$out/mtp"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
python -B scripts/freeze.py verify --candidate "$candidate" --test-dir "$panel" \
  --lock-sha256 7c4e13eccd67658ca8d11841eed2214761e479278891a0ee48e57ba6ad8259d3
unset IDS ROUND_BETA DETERMINISTIC SYNCHRONOUS
export FREEZE="$panel/freeze.json" SAMPLE_IDS="$panel/ids/sample.txt" PHASE=greedy
export PREWARM=auto CAP=128 REPEATS=1 WIDTH=8 PREFILL=-1 MOE=auto DRAFT_BACKEND=flashinfer
exec bash scripts/compare.sh test "$out" "$panel/test.jsonl" "$candidate" candidate incoai original
