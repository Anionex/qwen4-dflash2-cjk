#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
mkdir -p work/measure
test -s work/smoke-train/reloaded.json
if [[ ! -f work/full32/summary.json ]]; then
  python scripts/measure.py work/measure/full32.json python scripts/teacher.py \
    --server configs/teacher-long.json --prompts data/probe32k_safe.jsonl \
    --out work/full32 --stage both --max-tokens 112 --greedy --batch 1
fi
if [[ ! -f work/chunk32/summary.json ]]; then
  python scripts/measure.py work/measure/chunk32.json python scripts/teacher.py \
    --server configs/teacher-chunked.json --prompts work/full32/raw.jsonl \
    --out work/chunk32 --stage capture --batch 1
fi
python scripts/feature_check.py work/full32 work/chunk32 work/compare32.json
if [[ ! -f work/train32/profile.json ]]; then
  python scripts/measure.py work/measure/train32.json python scripts/train.py \
    --base models/original --init models/incoai --bindings work/bindings.safetensors \
    --train work/full32/features.jsonl --profile-32k --steps 2 --out work/train32 \
    --chunk 32 --checkpoint-loss
fi
