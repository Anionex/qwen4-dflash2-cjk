#!/bin/bash
# Independent native capture on the GPU that owns the 96-scene diagnostic.
set -eo pipefail
d=work/capacity-v1
mkdir -p work/continuation/prompts
python "$d/src/continuation_pools.py" --out work/continuation/prompts
# Reuse the exact selection script, varying only the planned row count and location.
python - "$d" <<'PY'
from pathlib import Path
import sys
d=Path(sys.argv[1])
s=(d/'src/banks.sh').read_text()
assert s.count('--limit 2640')==1
s=s.replace('--limit 2640','--limit 600')
(d/'inputs/repeat-pipeline.sh').write_text(s)
PY
for name in valid01 fresh01;do
  mkdir -p "$d/$name"
  if [[ ! -s "$d/$name/.target-verified.json" ]]; then cp -n "$d/cross96/.target-verified.json" "$d/$name/";fi
done
bash "$d/inputs/repeat-pipeline.sh"
