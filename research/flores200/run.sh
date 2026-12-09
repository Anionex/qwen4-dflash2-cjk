#!/bin/bash
# Execute in the repository root with a pinned evaluation environment.
set -eo pipefail
export SGLANG_SRC="$PWD/src/sglang-eval"
source scripts/env.sh
drv=${DRIVER:-research/flores200}
inputs=${INPUTS:-work/flores200/panel}
out=${OUTPUT:-work/flores200/results}
window=${WINDOW:-work/capacity-v1/exports/Window1600/serving}
longer=${LONGER:-work/capacity-v1/exports/Window4800/serving}
mix=${MIX:-work/frozen}
export PYTHONPATH="$PWD/$drv:$PYTHONPATH"
if [[ -n "${WAIT_FOR:-}" ]]; then
  while [[ ! -s "$WAIT_FOR" ]]; do sleep 15; done
  test "$(cat "$WAIT_FOR")" = 0
fi
for panel in primary auxiliary; do
  mkdir -p "$out/$panel/measure"
  if [[ -f work/runtime-auto/.target-verified.json && ! -e "$out/$panel/.target-verified.json" ]]; then
    cp work/runtime-auto/.target-verified.json "$out/$panel/"
  fi
  if [[ "$panel" == primary ]]; then
    order=(original ar Window1600 incoai MixEarly Window4800)
  else
    order=(Window4800 MixEarly incoai Window1600 ar original)
  fi
  for mode in "${order[@]}"; do
    echo "$(date -Is) starting $panel $mode"
    python -B scripts/measure.py "$out/$panel/measure/$mode-$(date +%s).json" python -B "$drv/measure_panel.py" \
      --window "$window" --longer "$longer" --mix "$mix" --inputs "$inputs" --out "$out" --panel "$panel" --mode "$mode"
    echo "$(date -Is) verified $panel $mode"
  done
done
