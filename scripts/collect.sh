#!/bin/bash
# Build a single replay bank and two training indices from a common raw pool.
set -euo pipefail
source "$(dirname "$0")/env.sh"
phase="${1:-all}"
out="${STUDY:-work/pilot}"
bank="${BANK:-work/features}"
raw="$out/generated"
prompts="$out/prompts"
case "${POOLS:-both}" in
  both) arms=(AB C);;
  AB|C) arms=("$POOLS");;
  *) echo 'POOLS expects AB, C or both' >&2; exit 2;;
esac
run() {
  local name=$1
  shift
  python scripts/measure.py "$out/measure/$name.json" python "$@"
}
if [[ "$phase" == all || "$phase" == generate ]]; then
  python scripts/pools.py prompts --data "${DATA:-data}" --out "$prompts" \
    --short "${SHORT:-800}" --medium "${MEDIUM:-140}" --long "${LONG:-80}"
  generation=()
  reuse=()
  case "${TRAIN_SAMPLING:-sample}" in
    sample) reuse+=(--training);;
    greedy)
      generation+=(--greedy)
      if [[ "${REUSE_GREEDY:-0}" == 1 ]];then reuse+=(--training);fi
      ;;
    *) echo 'TRAIN_SAMPLING expects sample or greedy' >&2; exit 2;;
  esac
  if [[ -n "${SOURCE_STUDY:-}" ]]; then
    python scripts/pools.py reuse --source "$SOURCE_STUDY" --out "$out" "${reuse[@]}"
  fi
  run generate scripts/teacher.py --stage generate --server "${GEN_CONFIG:-configs/teacher-generate.json}" \
    --prompts "$prompts/training.jsonl" --validation "$prompts/validation.jsonl" \
    --out "$raw" --max-tokens "${TRAIN_CAP:-384}" --validation-tokens "${VAL_CAP:-192}" \
    --batch "${GEN_BATCH:-32}" --batch-tokens "${GEN_BATCH_TOKENS:-57344}" "${generation[@]}"
fi
if [[ "$phase" == all || "$phase" == audit ]]; then
  python scripts/data_audit.py "$raw/validation.jsonl" --prompts "$prompts/validation.jsonl" \
    --teacher models/teacher --out "$out/audit-val" --audit-only
  feeds=(--pool "val=$raw/validation.jsonl")
  for arm in "${arms[@]}"; do
    weights=100,0,0
    if [[ "$arm" == C ]];then weights=60,25,15;fi
    python scripts/data_audit.py "$raw/raw.jsonl" --prompts "$prompts/training.jsonl" \
      --teacher models/teacher --out "$out/audit-$arm" --tokens "${QUOTA:-100000}" \
      --bucket-mix "$weights" --mix 60,10,10,10,10
    feeds+=(--pool "$arm=$out/audit-$arm/selected.jsonl")
  done
  python scripts/pools.py prepare --out "$out/indices" "${feeds[@]}"
fi
if [[ "$phase" == all || "$phase" == capture ]]; then
  capture=()
  if [[ "${SOFT_TARGETS:-0}" == 1 ]]; then
    bank="${BANK:-work/features-soft}"
    python scripts/patch_soft.py src/sglang src/sglang-soft
    export SGLANG_SRC="$PWD/src/sglang-soft"
    source scripts/env.sh
    capture+=(--soft-targets --bindings work/bindings.safetensors)
  fi
  run replay scripts/teacher.py --server "${CAPTURE_CONFIG:-configs/teacher-capture.json}" \
    --prompts "$out/indices/replay.jsonl" --out "$bank" --stage capture --batch 16 "${capture[@]}"
  python scripts/pools.py partition --out "$out/indices" --bank "$bank"
fi
case "$phase" in all|generate|audit|capture) ;; *) echo "expected all, generate, audit or capture" >&2; exit 2;;esac
