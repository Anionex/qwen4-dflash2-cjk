#!/bin/bash
# Runner binds only the local target, tokenizer, binary, worker and immutable controls.
set -euo pipefail
cd "$(dirname "$0")/.."
candidate=${1:?frozen model directory}
sealed=${2:?independent prompt directory}
run=${3:?new private result directory}
runner=${4:?local mac_bench.py wrapper}
tc=${5:?tc weights}
onpolicy=${6:?onpolicy weights}
py=${PYTHON:-.venv/bin/python}
test -x "$runner"
mkdir -p "$run"
verify() {
    PYTHONPATH=scripts "$py" -B - "$candidate" "$run" <<'PY'
from pathlib import Path
import sys, freeze
candidate,run=map(Path,sys.argv[1:])
seal=freeze.read_seal(candidate)
if seal.get('panel')!='independent':raise ValueError('wrong acceptance panel')
receipt=run/freeze.SEAL
if not receipt.exists():
    with receipt.open('xb') as f:f.write(freeze.canonical(seal))
if receipt.read_bytes()!=freeze.canonical(seal):raise ValueError('changed candidate')
print('verified',seal['candidate_sha256'],flush=True)
PY
}
verify
"$runner" --candidate "$candidate" --input scripts/mac_pilot.jsonl --out "$run/final-audit" --audit --repeats 1 --tokens 128
verify
"$runner" --candidate "$candidate" --input "$sealed/test.jsonl" --out "$run/final" --per-lang 10 --final
verify
"$py" -B scripts/mac_public.py --runner "$runner" --input "$sealed/test_public.jsonl" \
    --out "$run/public" --candidate "$candidate" --per-lang 4 --tc "$tc" --onpolicy "$onpolicy"
verify
if [[ ! -d "$run/package" ]]; then
    "$py" -B scripts/mac_release.py pack --root "$run" --candidate "$candidate" --out "$run/package"
fi
"$py" -B scripts/mac_release.py verify --root "$run/package"
