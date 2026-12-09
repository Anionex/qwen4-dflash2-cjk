#!/bin/bash
set -eo pipefail
d=work/capacity-v1
while [[ ! -f $d/logs/banks02.exit ]]; do sleep 15; done
test "$(cat "$d/logs/banks02.exit")" = 0
python -B "$d/v2/stage.py" --count 2640 --long
