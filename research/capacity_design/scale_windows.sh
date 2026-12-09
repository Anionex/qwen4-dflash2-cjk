#!/bin/bash
set -eo pipefail
d=work/capacity-v1
src=$d/dp
test "$(cat "$d/logs/stage2400-01.exit")" = 0
python -B "$src/windows.py" --stage stage2400 --tag window2400-01 --width 24 --batch 4 --steps 1600 --lr 0.00001
python -B "$src/factor_eval.py" --tag window2400-01 --steps 1600 800 400 --fit 32
