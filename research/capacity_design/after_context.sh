#!/bin/bash
set -eo pipefail
d=work/capacity-v1
while [[ ! -s "$d/logs/mixed400-01.exit" ]]; do sleep 15; done
test "$(cat "$d/logs/mixed400-01.exit")" = 0
python -B "$d/dp/coverage_trial.py" --match window6400-03 --tag coverage6400-03 --save 1600 3200 4800 6400
