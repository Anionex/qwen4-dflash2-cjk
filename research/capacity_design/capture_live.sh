#!/bin/bash
set -eo pipefail
d=work/capacity-v1
name=$1
pool=$2
limit=$3
cap=$4
case "$pool" in fresh) split=train;; new_validation) split=validation;; *) exit 2;; esac
srv="$d/servers"
out=$d/$name
mkdir -p "$out"
if [[ ! -f $srv/incoai.json ]];then
  python scripts/servers.py --out "$srv" --candidate models/incoai --context 32768 --prefill -1 --width 8 --draft-backend flashinfer --check-weights incoai
fi
if [[ ! -s "$out/.target-verified.json" && -f work/runtime-auto/.target-verified.json ]];then
  cp -n work/runtime-auto/.target-verified.json "$out/"
fi
python -u "$d/src/live_soft.py" capture --server "$srv/incoai.json" --prompts "work/continuation/prompts/$pool.jsonl" --split "$split" --out "$out" --max-tokens "$cap" --limit "$limit" --timeout 240
python -u "$d/src/live_soft.py" verify --out "$out"
