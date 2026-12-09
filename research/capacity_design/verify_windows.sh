#!/bin/bash
set -eo pipefail
d=work/capacity-v1/dp
python -B "$d/windows.py" --stage stage1200 --tag window1200-01 --width 24 --batch 4 --steps 320 --lr 0.00001
python -B "$d/factor_eval.py" --tag window1200-01 --steps 320 160 80 --fit 16
