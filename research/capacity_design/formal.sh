#!/bin/bash
set -eo pipefail
d=work/capacity-v1
src=$d/formal
cd "${CJK_ROOT:-$PWD}"
test -f scripts/env.sh
while [[ ! -f $d/logs/independent01.exit ]]; do sleep 20; done
test "$(cat $d/logs/independent01.exit)" = 0
test "$(cat $d/logs/crossbaseline01.exit)" = 0
python -B "$src/stage.py" --count 600 --independent
python -B "$src/factor_model.py" stage600
order=(ABCD BCDA CDAB DABC ACDB)
seeds=(719 2026 3457 9323 16843)
for n in 0 1 2 3 4;do
  seed=${seeds[$n]}
  arms=${order[$n]}
  tag=paired600-s$seed
  python -B "$src/factor_train.py" --bank stage600 --calibration stage600 --tag "$tag" --steps 256 --lr 0.00001 --anchors 48 --batch 4 --save 256 --rolling 64 --arms "${arms:0:1}" "${arms:1:1}" "${arms:2:1}" "${arms:3:1}" --seed "$seed" --exclusive
  python -B "$src/cross_metrics.py" "$tag"
done
