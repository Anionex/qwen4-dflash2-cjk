#!/bin/bash
set -eo pipefail
d=work/capacity-v1
python -B "$d/v2/factor_model.py" stage1200
python - "$d/stage1200" <<'PY'
from pathlib import Path
import sys,json
d=Path(sys.argv[1])
a,b=[json.loads((d/file).read_text()) for file in ['calibration-v1.json','calibration.json']]
assert a.pop('script')!=b.pop('script')
assert a==b,(a,b)
PY
python -B "$d/v2/factor_train.py" --bank stage1200 --calibration stage1200 --tag frontier1200-02 --steps 400 --lr 0.00001 --anchors 48 --batch 4 --save 64 200 400 --arms A B
python -B "$d/v2/factor_eval.py" --tag frontier1200-02 --steps 400 200 64 --fit 16
