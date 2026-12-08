#!/bin/bash
# One process per mode. Pass the same arguments again to resume an interrupted run.
# Example: bash scripts/compare.sh validation work/val work/pilot/prompts/validation.jsonl work/winner/serving ar mtp original incoai candidate
set -euo pipefail
cd "$(dirname "$0")/.."
export SGLANG_SRC="${SGLANG_SRC:-$PWD/src/sglang-eval}"
source scripts/env.sh
split=$1
out=$2
prompts=$3
candidate=$4
shift 4
if [[ "$split" != "test" && "$split" != "validation" ]]; then echo 'bad split' >&2; exit 2; fi
if [[ "$#" == 0 ]]; then set -- ar mtp original incoai candidate tc onpolicy be dmtp; fi
extra=()
if [[ "$split" == test ]]; then
  lock="${FREEZE:-$(dirname "$prompts")/freeze.json}"
  test -s "$lock"
  extra+=(--freeze "$lock")
fi
if [[ -n "${IDS:-}" ]]; then extra+=(--ids "@$IDS"); fi
if [[ -n "${SAMPLE_IDS:-}" ]]; then extra+=(--sample-ids "@$SAMPLE_IDS"); fi
python scripts/patch_dmtp.py "$SGLANG_SRC" --verify
python scripts/patch_qsa.py "$SGLANG_SRC" --verify
mkdir -p "$out"/{servers,measure}
modes=()
drafts=()
if [[ "${ROUND_BETA:-0}" == 1 ]];then drafts+=(--round-beta);fi
if [[ "${DETERMINISTIC:-0}" == 1 ]];then drafts+=(--deterministic);fi
if [[ "${SYNCHRONOUS:-0}" == 1 ]];then drafts+=(--synchronous);fi
for spec in "$@"; do
  if [[ "$spec" == *=* ]]; then
    [[ "$split" == validation ]] || { echo 'sweep aliases are validation only' >&2; exit 2; }
    drafts+=(--draft "$spec")
  fi
  modes+=("${spec%%=*}")
done
python scripts/servers.py --out "$out/servers" --candidate "$candidate" --width "${WIDTH:-8}" \
  --prefill "${PREFILL:--1}" --moe "${MOE:-auto}" --draft-backend "${DRAFT_BACKEND:-flashinfer}" "${drafts[@]}" \
  --check-weights "${modes[@]}"
failure=0
for mode in "${modes[@]}"; do
  echo "$(date -Is) starting $mode"
  cfg="$out/servers/$mode.json"
  if [[ ! -s "$cfg" ]]; then echo "Unknown mode $mode" >&2; exit 2; fi
  if python scripts/measure.py "$out/measure/$mode-$(date +%s).json" python scripts/bench.py \
      --server "$cfg" --mode "$mode" --split "$split" --out "$out" --prompts "$prompts" \
      --phase "${PHASE:-all}" --prewarm-contexts "${PREWARM:-auto}" --natural-eos \
      --max-new-tokens "${CAP:-128}" --repeats "${REPEATS:-3}" \
      --sample-repeats "${SAMPLE_REPEATS:-1}" --draws "${DRAWS:-128}" "${extra[@]}"; then
    echo "$(date -Is) completed $mode"
  else
    echo "$(date -Is) failed $mode" >&2
    failure=1
  fi
done
exit "$failure"
