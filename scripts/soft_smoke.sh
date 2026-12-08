#!/bin/bash
# Run the projection canary and a complete KL export cycle on 16 approved rows.
set -euo pipefail
source "$(dirname "$0")/env.sh"
out="${1:-work/soft-smoke}"
test ! -e "$out"
mkdir -p "$out"
python scripts/patch_soft.py src/sglang src/sglang-soft
(
  export SGLANG_SRC="$PWD/src/sglang-soft"
  source scripts/env.sh
  python scripts/measure.py "$out/measure-capture.json" python scripts/teacher.py \
    --stage capture --server configs/teacher-capture.json --soft-targets \
    --prompts work/pilot/audit-AB/selected.jsonl --limit 16 --batch 16 \
    --bindings work/bindings.safetensors --out "$out/bank"
)
python scripts/measure.py "$out/measure-train.json" python scripts/train.py \
  --base models/original --init models/incoai --bindings work/bindings.safetensors \
  --train "$out/bank/features.jsonl" --out "$out/train" --smoke --objective kl \
  --chunk 32 --checkpoint-loss
test -s "$out/train/reloaded.json"
