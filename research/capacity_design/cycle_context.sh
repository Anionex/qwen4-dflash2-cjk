#!/bin/bash
set -eo pipefail
d=work/capacity-v1
if [[ -n "${WAIT_FOR:-}" ]]; then
    while [[ ! -s "$WAIT_FOR" ]]; do sleep 10; done
    test "$(cat "$WAIT_FOR")" = 0
fi
python -B "$d/dp/coverage_trial.py" --match mixed1200-C --tag cycle1200-C --save 800 1600 3200 4800
