#!/bin/bash
# Identical anchor count, optimizer and validation panel. Keep whole teacher prefixes.
set -eo pipefail
d=work/capacity-v1
for pending in rep2400-01 mix-plan01; do
    while [[ ! -s "$d/logs/$pending.exit" ]]; do sleep 15; done
    test "$(cat "$d/logs/$pending.exit")" = 0
done
for context in B C; do
    python -B "$d/dp/mixed_windows.py" --tag "mixed400-$context" --context "$context" \
        --extra answers400 --steps 1600 --lr 0.00003 --save 800 1600
done
