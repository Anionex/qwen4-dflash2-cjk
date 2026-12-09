#!/usr/bin/env bash
# Launch from the project root. Each run has its own evidence, log and exit status.
set -eo pipefail
label=$1
task=$2
cap=$3
home=work/cross-language-v1
test -n "$label" && test "$label" = "${label//[^A-Za-z0-9_-]/}"
mkdir -p "$home/$label"
exec 9>"$home/$label/.running"
flock -n 9
trap 'rc=$?; echo "$rc" > "$home/logs/$label.exit.tmp"; mv "$home/logs/$label.exit.tmp" "$home/logs/$label.exit"' EXIT
export SGLANG_SRC="$PWD/src/sglang-eval"
source scripts/env.sh
export PYTHONPATH="$PWD/$home/src:$PYTHONPATH"
export SGLANG_DISABLE_DFLASH2_FUSED_SELECT=1
test -e "$home/$label/.target-verified.json" || cp work/live-val128/.target-verified.json "$home/$label/"
timeout --signal=TERM --kill-after=60 5400 python -u "$home/src/capture.py" --server "$home/src/runtime.json" --prompts "$home/src/$task.jsonl" --out "$home/$label" --cap "$cap"
