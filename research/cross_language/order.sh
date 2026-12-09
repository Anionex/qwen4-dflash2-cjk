#!/usr/bin/env bash
set -eo pipefail
export SGLANG_SRC="$PWD/src/sglang-eval"
source scripts/env.sh
d=work/cross-language-v1
trap 'rc=$?; echo "$rc" > "$d/logs/ranks.exit.tmp"; mv "$d/logs/ranks.exit.tmp" "$d/logs/ranks.exit"' EXIT
timeout 5400 bash -c 'until test -s "$1/logs/follow.exit"; do sleep 3; done' _ "$d"
test "$(cat "$d/logs/follow.exit")" = 0
timeout --signal=TERM --kill-after=30 1200 python -u "$d/src/selector_order.py" "$d/main01" "$d/repeat01"
