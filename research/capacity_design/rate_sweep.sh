#!/bin/bash
set -eo pipefail
d=work/capacity-v1
while [[ ! -s $d/logs/window6400-01.exit ]]; do sleep 15; done
test "$(cat "$d/logs/window6400-01.exit")" = 0
python -B "$d/dp/long_schedule.py" --tag window6400-03 --match window6400-01 --lr 0.00003
