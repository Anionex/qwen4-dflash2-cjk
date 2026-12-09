#!/bin/bash
set -eo pipefail
d=work/capacity-v1
for pending in stage1200plus-01 coverage6400-03 ${AFTER_JOB:-}; do
    while [[ ! -s "$d/logs/$pending.exit" ]]; do sleep 15; done
    test "$(cat "$d/logs/$pending.exit")" = 0
done
if [[ "$#" == 0 ]]; then set -- C B; fi
for context in "$@"; do
    [[ "$context" == C || "$context" == B ]] || exit 2
    python -B "$d/dp/mixed_windows.py" --tag "mixed1200-$context" --context "$context" \
        --extra answers1200 --steps 4800 --lr 0.00003 --save 800 1600 3200 4800
done
