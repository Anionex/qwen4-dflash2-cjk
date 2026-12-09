#!/usr/bin/env bash
set -eo pipefail
export SGLANG_SRC="$PWD/src/sglang-eval"
source scripts/env.sh
d=work/cross-language-v1
trap 'rc=$?; echo "$rc" > "$d/logs/follow.exit.tmp"; mv "$d/logs/follow.exit.tmp" "$d/logs/follow.exit"' EXIT
timeout 5500 bash -c 'until test -s "$1/logs/main01.exit"; do sleep 4; done' _ "$d"
test "$(cat "$d/logs/main01.exit")" = 0
test -s "$d/main01/summary.json"
test ! -e "$d/logs/repeat01.log"
bash "$d/src/run.sh" repeat01 repeat 128 > "$d/logs/repeat01.log" 2>&1
timeout --signal=TERM --kill-after=30 1200 python -u "$d/src/replay.py" "$d/main01" "$d/repeat01"
