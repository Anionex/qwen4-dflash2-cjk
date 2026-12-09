#!/usr/bin/env bash
# Verify the archived diagnostic run on CPU. No external I/O or model updates.
set -euo pipefail
cd "$(dirname "$0")/../.."
d=.run/analysis/distill-audit
s=research/distill_audit
py=.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1
(
  cd "$d"
  echo 'd8283e28b9ab873aaabf8593f4cd476bd08af1ecf9fa6bfa111cca25e945cff4  raw.sha256' | shasum -a 256 -c -
  shasum -a 256 -c raw.sha256
  for j in cross soft credit loss order walk controls; do
    test "$(cat "logs/${j}01.exit")" = 0
  done
)
"$py" scripts/check_selection.py --stage 11 > "$d/selection-audit.json"
"$py" "$s/analyze.py" soft cross
"$py" "$s/credit.py"
"$py" "$s/history.py"
"$py" "$s/summary.py"
(
  cd "$d"
  echo 'd8283e28b9ab873aaabf8593f4cd476bd08af1ecf9fa6bfa111cca25e945cff4  raw.sha256' | shasum -a 256 -c -
)
