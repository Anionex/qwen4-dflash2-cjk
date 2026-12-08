#!/bin/bash
# Replay exported checkpoints on the host with the original validation features.
# Example: bash scripts/replay_live.sh work/replay-live Stream=work/live-study/runs/C
set -euo pipefail
source "$(dirname "$0")/env.sh"
out=${1:?supply a fresh output directory}
shift
(( $# )) || { echo "Expected Label=run-directory" >&2; exit 2; }
pilot=${PILOT:-work/pilot}
val="$pilot/indices/val.jsonl"
bindings=${BINDINGS:-work/bindings.safetensors}
mkdir -p "$out"
extras=()
drafts=(--draft incoai=models/incoai --draft "C200=$pilot/longer-1e-5/C/step-000200/serving")
for spec in "$@"; do
  name=${spec%%=*}
  run=${spec#*=}
  [[ $spec == *=* && $name =~ ^[A-Za-z][A-Za-z0-9_-]*$ && -s "$run/run.json" ]] || exit 2
  extras+=(--extra "$spec")
  for checkpoint in "$run"/step-*; do
    step=${checkpoint##*/step-}
    [[ $step =~ ^[0-9]+$ && -s "$checkpoint/roundtrip.json" ]] || exit 2
    label="$name$((10#$step))"
    dest="$out/$label"
    drafts+=(--draft "$label=$checkpoint/serving")
    if [[ ! -s "$dest/validation.json" ]]; then
      python scripts/train.py --evaluate --base models/original --init "$checkpoint/serving" \
        --bindings "$bindings" --val "$val" --out "$dest" --chunk 32 --checkpoint-loss
    fi
    python - "$checkpoint" "$dest" "$pilot/runs/incoai" <<'PY'
from pathlib import Path
import json, sys
from rank_validation import checksum, read

cp, dest, ref = map(Path, sys.argv[1:])
prior, replay, origin = (read(p/"run.json") for p in (cp.parent, dest, ref))
audit = read(cp/"roundtrip.json")
if not (prior["deferred_validation_rows"] == replay["val_rows"] == origin["val_rows"] == 98
        and prior["val_rows"] == 0 and replay["options"]["evaluate"]
        and prior["validation_sha256"] == replay["validation_sha256"] == origin["validation_sha256"]
        and all(prior["sha256"][key] == replay["sha256"][key] == origin["sha256"][key]
                for key in ("val", "base", "bindings", "config"))
        and prior["sha256"]["init"] == origin["sha256"]["init"]
        and audit["bitwise_equal"] and not audit["config_differences"] and audit["tensors"] == 81
        and replay["sha256"]["init"] == audit["export_sha256"] == checksum(cp/"serving/model.safetensors")):
    raise ValueError(f"Unmatched validation replay for {cp}")
raw = (dest/"validation.json").read_bytes()
if len(json.loads(raw)["rows"]) != 98:
    raise ValueError("Incomplete validation")
path = cp/"validation.json"
if path.exists():
    if path.read_bytes() != raw:
        raise ValueError("Refusing to replace an earlier evaluation")
else:
    with path.open("xb") as f:
        f.write(raw)
PY
  done
done
python scripts/rank_validation.py --runs "$pilot/runs" --matched-pilot --data "${DATA:-data}" \
  "${extras[@]}" --out "$out/rank.json"
python scripts/validation_prefix.py --out "$out/replayed" --val "$val" \
  --bindings "$bindings" --chunk 32 --caps 96 128 192 "${drafts[@]}"
python scripts/validation_prefix.py --out "$out/live" --val "${LIVE_VAL:-work/live-val128/features.jsonl}" \
  --bindings "$bindings" --chunk 32 --caps 96 128 "${drafts[@]}"
