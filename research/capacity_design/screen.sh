#!/bin/bash
# Ordinary fixed runtime, all 218 registered review prompts, interleaved trial order.
set -eo pipefail
cd "${PROJECT_ROOT:-$PWD}"
d=work/capacity-v1
out=$d/${SCREEN:-screen01}
prompts=work/continuation/prompts/validation.jsonl
echo "1af5ddcc79da230706d5fdd2ca9a2cefd50161eef04f28d90431a2714e8c1f81  $prompts" | sha256sum -c -
if [[ -n "${WAIT_FOR:-}" ]]; then
  while [[ ! -s "$WAIT_FOR" ]]; do sleep 8; done
  test "$(cat "$WAIT_FOR")" = 0
fi
mkdir -p "$out"
cp -n work/runtime-auto/.target-verified.json "$out/"
export PHASE=greedy REPEATS=2 CAP=128 WIDTH=8 PREFILL=-1 MOE=auto DRAFT_BACKEND=flashinfer
export SGLANG_SRC="$PWD/src/sglang-eval"
unset SGLANG_OPTIMIZE_DFLASH Q4_CJK_TAPS
for candidate in "$@"; do
  case "$candidate" in
    MixEarly) run=MixEarly=work/frozen ;;
    incoai|original|heretic|tc) run=$candidate ;;
    *)
      folder=$d/exports/$candidate
      tries=0
      until [[ -s $folder/received.json || -s $folder/roundtrip.json && -s $folder/serving/model.safetensors ]]; do
        (( ++tries < 90 )) || exit 3
        sleep 10
      done
      python - "$folder" <<'PY'
from pathlib import Path
from bench import sha,load
import sys
path=Path(sys.argv[1])
audit=load(path/'roundtrip.json')
assert audit["bitwise_equal"] and audit["config_differences"]=={}
assert sha(path/'serving/model.safetensors')==audit['export_sha256']
PY
      run=$candidate=$folder/serving ;;
  esac
  bash scripts/compare.sh validation "$out" "$prompts" work/frozen "$run"
  python - "$out/$candidate/greedy" <<'PY'
from pathlib import Path
from bench_report import completed,summarize
import sys
meta,rows=completed(Path(sys.argv[1]))
assert len(rows)==436 and meta['split']=='validation'
print('screen',meta['mode'],[(l,round(s['tokens_s'],3),round(s['al'],4)) for l in ['zh','ja','ko','en','code']
     for s in [summarize([v for v in rows.values() if v['lang']==l])]],flush=True)
PY
done
