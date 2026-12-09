#!/bin/bash
# Apply each loss separately to the exact archived visits of the 1,600-step arm.
set -eo pipefail
d=work/capacity-v1
if [[ -n "${WAIT_FOR:-}" ]]; then
    while [[ ! -s "$WAIT_FOR" ]]; do sleep 15; done
    test "$(cat "$WAIT_FOR")" = 0
fi
for mode in center relative direct; do
    python -B "$d/dp/representation.py" --mode "$mode" --tag "rep2400-$mode" --weight 0.5
done
