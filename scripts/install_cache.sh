#!/bin/bash
# Optional CUDA 13.0 cache, scoped to the SM120 host. The training environment is unchanged.
set -euo pipefail
cd "$(dirname "$0")/.."
dest="${1:-wheels/jit}"
mkdir -p "$dest"
for spec in \
 '85b8e689e0fb087bd36459b1ed293a7298b584b20620b01dac7b86188f7809fb flashinfer_jit_cache' \
 '652f8fd8f08ac0b746af5d208b5327aff1f4d3a7c3dee7ef01bf745051bd8710 flashinfer_jit_cache_sm120f'
do
  read -r digest name <<<"$spec"
  file="$name-0.7.6.post1+cu130-cp39-abi3-manylinux_2_28_x86_64.whl"
  if [[ ! -e "$dest/$file" ]]; then
    curl -fLsS --retry 3 --connect-timeout 12 --max-time 1200 -C - \
      "https://github.com/flashinfer-ai/flashinfer/releases/download/v0.7.6.post1/${file/+/%2B}" -o "$dest/$file.part"
    echo "$digest  $dest/$file.part" | sha256sum --check
    mv -n "$dest/$file.part" "$dest/$file"
  fi
  echo "$digest  $dest/$file" | sha256sum --check
  packages+=("$dest/$file")
done
uv pip install --python env/train/bin/python --no-index --offline --no-deps --target env/sm120 "${packages[@]}"
PYTHONPATH="$PWD/env/sm120" env/train/bin/python - <<'PY'
import flashinfer_jit_cache as jit
[p] = jit.get_jit_cache_providers()
assert p.provider_id == "sm120f" or "sm120f" in p.cuda_architectures
print(p.provider_id, p.version, sorted(p.cuda_architectures), len(p.modules))
PY
