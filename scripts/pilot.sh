#!/bin/bash
# Run one or more controlled arms. The feature indices carry the complete prefixes.
set -euo pipefail
source "$(dirname "$0")/env.sh"
out="${STUDY:-work/pilot}"
indices="$out/indices"
runs="${RUNS:-$out/runs}"
mkdir -p "$runs"
if (( $# == 0 ));then set -- incoai original C B A;fi
for mode in "$@"; do
  params=(--base models/original --bindings work/bindings.safetensors --val "${VAL_INDEX:-$indices/val.jsonl}"
          --out "$runs/$mode" --chunk "${CHUNK:-32}" --lr "${LR:-1e-5}" --seed 42
          --anchors "${ANCHORS:-48}" --batch 4 --checkpoint-loss)
  case "$mode" in
    original|incoai) params+=(--evaluate) ;;
    A|B|C)
      list=AB
      if [[ "$mode" == C ]];then list=C;fi
      if [[ -n "${LANGUAGE_MIX:-}" ]];then params+=(--mix "$LANGUAGE_MIX");fi
      if [[ -n "${ANCHOR_PREFIX:-}" ]];then params+=(--anchor-prefix "$ANCHOR_PREFIX");fi
      if [[ -n "${OBJECTIVE:-}" ]];then params+=(--objective "$OBJECTIVE");fi
      if [[ -n "${TEACHER_TEMPERATURE:-}" ]];then params+=(--teacher-temperature "$TEACHER_TEMPERATURE");fi
      if [[ -n "${SELECTOR_OBJECTIVE:-}" ]];then params+=(--selector-objective "$SELECTOR_OBJECTIVE");fi
      if [[ "${DEFER_VALIDATION:-0}" == 1 ]];then params+=(--defer-validation);fi
      params+=(--train "$indices/$list.jsonl" --arm "$mode" --anchor-budget "${BUDGET:-9600}"
               --save-every "${INTERVAL:-25}")
      if [[ -f "$runs/$mode/last.pt" ]];then params+=(--resume);fi
      ;;
    *) echo "unexpected arm $mode" >&2; exit 2;;
  esac
  if [[ "$mode" == incoai || "$mode" == B || "$mode" == C ]];then params+=(--init models/incoai);fi
  python scripts/measure.py "$runs/measure/$mode.json" python scripts/train.py "${params[@]}"
done
