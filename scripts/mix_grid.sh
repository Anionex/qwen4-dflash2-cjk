#!/bin/bash
# Equal-weight 2 x 2 grid. Reuse a prior cell only when both inputs and its export match.
set -euo pipefail
source "$(dirname "$0")/env.sh"
root=${GRID_ROOT:-work/blends}
mkdir -p "$root"
inputs=(--draft incoai=models/incoai)
cell() {
  local name=$1 out="$root/$2" left=$3 right=$4
  if [[ ! -e "$out" ]]; then
    python scripts/blend.py --base models/incoai --alpha 0.5 \
      --left "$left" --right "$right" --out "$out"
  fi
  python - "$out" "$left" "$right" <<'PY'
import sys
from pathlib import Path
from common import LOCK
from rank_validation import read, checksum

out, left, right = map(Path, sys.argv[1:])
info = read(out/"blend.json")
if not (info["initialization"]["model_sha256"] == LOCK["incoai"]["files"]["model.safetensors"]["sha256"]
        and info["teacher_revision"] == LOCK["teacher"]["revision"]
        and info["left_weight"] == info["right_weight"] == .5 and info["finite"]
        and info["reload"]["bitwise_equal"] and not info["reload"]["config_differences"]
        and info["roundtrip_sha256"] == checksum(out/"roundtrip.json")
        and info["candidate_sha256"] == checksum(out/"serving/model.safetensors")
        and info["config_sha256"] == checksum(out/"serving/config.json")):
    raise ValueError("changed blend output " + str(out))
for side, folder in (("left", left), ("right", right)):
    item = info[side]
    if not (item["model_sha256"] == checksum(folder/"serving/model.safetensors")
            and item["run_sha256"] == checksum(folder.parent/"run.json")
            and item["roundtrip_sha256"] == checksum(folder/"roundtrip.json")):
        raise ValueError("changed blend source " + str(folder))
PY
  inputs+=(--draft "$name=$out/serving")
}
ce=work/scale/runs/C/step-000400
sharp=work/scale/sharp/C/step-000500
early=work/pilot/early-128/C/step-000100
standard=work/pilot/longer-1e-5/C/step-000200
cell MixEarly CE-Early100 "$ce" "$early"
cell MixC200 CE-C200 "$ce" "$standard"
cell SharpEarly Sharp-Early100 "$sharp" "$early"
cell SharpC200 Sharp-C200 "$sharp" "$standard"
python scripts/validation_prefix.py --out "$root/grid-replayed" --val work/pilot/indices/val.jsonl \
  --bindings work/bindings.safetensors --chunk 32 --caps 96 128 "${inputs[@]}"
python scripts/validation_prefix.py --out "$root/grid-live" --val work/live-val128/features.jsonl \
  --bindings work/bindings.safetensors --chunk 32 --caps 96 128 "${inputs[@]}"
