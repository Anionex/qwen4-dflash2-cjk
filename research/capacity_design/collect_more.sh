#!/bin/bash
set -eo pipefail
d=work/capacity-v1
while [[ ! -f $d/logs/scale2400-01.exit ]]; do sleep 10; done
test "$(cat "$d/logs/scale2400-01.exit")" = 0
test "$(cat "$d/logs/banks02.exit")" = 0
echo "306d8c0e58c8987457e573daf7e8ed3d526a3de172d9eaea191664c8ee263f19  $d/inputs/more1200.jsonl" | sha256sum -c -
python -u "$d/src/live_soft.py" capture --server "$d/servers/incoai.json" --prompts "$d/inputs/more1200.jsonl" --split train --out "$d/more01" --max-tokens 512 --limit 1200 --timeout 240
python -u "$d/src/live_soft.py" verify --out "$d/more01"
