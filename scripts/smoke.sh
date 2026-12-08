#!/bin/bash
# From a verified source overlay and a complete set of locked public models.
set -euo pipefail
source "$(dirname "$0")/env.sh"
mkdir -p work/measure
for init in original incoai; do
  python scripts/convert.py "models/$init" --base "$init" > "work/roundtrip-$init.json"
done
python scripts/common.py models/teacher > work/tokenizer.json
if [[ ! -e work/smoke/summary.json ]]; then
  python scripts/measure.py work/measure/smoke-capture.json python scripts/teacher.py \
    --server configs/teacher.json --prompts data/smoke.jsonl --out work/smoke \
    --stage smoke --max-tokens 128 --greedy --bindings work/bindings.safetensors
fi
if [[ ! -e work/smoke-train/reloaded.json ]]; then
  extra=()
  if [[ -f work/smoke-train/last.pt ]]; then extra+=(--resume); fi
  python scripts/measure.py work/measure/smoke-train.json python scripts/train.py \
    --base models/original --init models/incoai --bindings work/bindings.safetensors \
    --train work/smoke/features.jsonl --out work/smoke-train --smoke --chunk 32 \
    --checkpoint-loss "${extra[@]}"
fi
test -s work/smoke-train/reloaded.json
test -s work/smoke-train/step-000010/serving/model.safetensors
python scripts/servers.py --out work/smoke-servers --candidate work/smoke-train/step-000010/serving
python scripts/measure.py work/measure/reloaded-server.json python scripts/bench.py \
  --server work/smoke-servers/candidate.json --mode candidate --split validation \
  --out work/reloaded-serving --prompts data/smoke.jsonl --phase greedy --max-new-tokens 32 --repeats 1
