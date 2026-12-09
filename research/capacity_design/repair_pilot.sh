#!/bin/bash
set -eo pipefail
d=work/capacity-v1
src=$d/formal
while [[ ! -f $d/logs/formal01.exit ]]; do sleep 8; done
test "$(cat "$d/logs/formal01.exit")" = 0
for mode in hinge band ce; do
  python -B "$src/repair.py" --tag "repair600-v2-$mode" --bank stage600 --match paired600-s719 --mode "$mode"
done
python -B "$src/factor_eval.py" --tag paired600-s719 --arms A B --steps 256 --fit 20
for mode in hinge band ce; do
  python -B "$src/factor_eval.py" --tag "repair600-v2-$mode" --fit 20
done
