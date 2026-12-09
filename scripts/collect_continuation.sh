#!/bin/bash
# Collect complete, committed teacher states on the common evaluation runtime.
set -euo pipefail
cd "$(dirname "$0")/.."
export SGLANG_SRC="$PWD/src/sglang-eval"
source scripts/env.sh
study=${STUDY:-work/continuation}
pool=${1:-fresh}
case "$pool" in fresh|remaining|prior) ;; *) exit 2 ;; esac
cap=${CAP:-128}
budget=${ANCHOR_BUDGET:-153600}
prompts="$study/prompts/$pool.jsonl"
bank="$study/$pool/bank"
indices="$study/$pool/indices"
python scripts/patch_qsa.py "$SGLANG_SRC" --verify
python scripts/patch_dmtp.py "$SGLANG_SRC" --verify
python scripts/continuation_pools.py --out "$study/prompts"
cmp "$study/prompts/inventory.json" evidence/continuation/inventory.json
python scripts/servers.py --out "$study/servers" --candidate models/incoai \
  --context 32768 --prefill -1 --width 8 --draft-backend flashinfer --check-weights incoai
mkdir -p "$bank"
if [[ -s work/runtime-auto/.target-verified.json ]]; then
  cp -n work/runtime-auto/.target-verified.json "$bank/"
fi
python - <<'PY'
from pathlib import Path
from teacher import extract_bindings
extract_bindings(Path('models/teacher'), Path('work/bindings.safetensors'), reuse=True)
PY
python -u scripts/live_capture.py capture --server "$study/servers/incoai.json" \
  --prompts "$prompts" --split train --out "$bank" --max-tokens "$cap" --timeout 180
python scripts/continuation_audit.py "$pool=$bank/responses.jsonl" --out "$study/$pool/language.json"
if [[ ! -f "$indices/summary.json" ]]; then
  python scripts/live_select.py --bank "$bank" --out "$indices" --prompts "$prompts" \
    --all-eligible --max-tokens "$cap" --anchor-budget "$budget"
fi
