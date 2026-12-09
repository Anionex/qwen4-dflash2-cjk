#!/bin/bash
# Exploratory repeat after the predeclared two-token probe. No test prompts are decoded.
set -euo pipefail
cd "$(dirname "$0")/.."
export SGLANG_SRC="${SGLANG_SRC:-$PWD/src/sglang-eval}"
source scripts/env.sh
candidate=${1:?frozen candidate directory}
panel=${2:?assembled independent panel directory}
out=${3:?separate output directory}
test ! -e "$out/greedy"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
python -B scripts/freeze.py verify --candidate "$candidate" --test-dir "$panel" \
  --lock-sha256 7c4e13eccd67658ca8d11841eed2214761e479278891a0ee48e57ba6ad8259d3
unset IDS ROUND_BETA DETERMINISTIC SYNCHRONOUS
export FREEZE="$panel/freeze.json" SAMPLE_IDS="$panel/ids/sample.txt"
export PHASE=distribution DRAWS=512 PREWARM=auto WIDTH=8 PREFILL=-1 MOE=auto DRAFT_BACKEND=flashinfer
exec bash scripts/compare.sh test "$out" "$panel/test.jsonl" "$candidate" ar candidate original
