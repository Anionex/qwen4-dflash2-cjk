#!/bin/bash
set -eo pipefail
d=work/capacity-v1
while [[ ! -s "$d/logs/more1200-01.exit" ]]; do sleep 15; done
test "$(cat "$d/logs/more1200-01.exit")" = 0
python -B "$d/v2/extend_stage.py" --count 1200
