#!/bin/bash
# Keep offline capture and the common evaluation engine in separate trees.
set -euo pipefail
cd "$(dirname "$0")/.."
export SGLANG_SRC="${SGLANG_SRC:-$PWD/src/sglang-eval}"
source scripts/env.sh
if [[ ! -d "$SGLANG_SRC" ]]; then
  mkdir -p "$SGLANG_SRC"
  cp -a src/sglang/python "$SGLANG_SRC/"
fi
if ! python scripts/patch_dmtp.py "$SGLANG_SRC" --verify 2>/dev/null; then
  python scripts/patch_dmtp.py "$SGLANG_SRC" --check
  python scripts/patch_dmtp.py "$SGLANG_SRC"
  python scripts/patch_dmtp.py "$SGLANG_SRC" --verify
fi
python scripts/patch_qsa.py "$SGLANG_SRC" --check
python scripts/patch_qsa.py "$SGLANG_SRC"
python scripts/patch_qsa.py "$SGLANG_SRC" --verify
python scripts/patch_dmtp.py "$SGLANG_SRC" --verify
python scripts/runtime_check.py work/runtime-eval.json
