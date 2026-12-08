# Source this file from bash. All paths stay under the checkout.
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$PWD/env/train/bin:$CUDA_HOME/bin:$PATH"
export PYTHONPATH="$PWD/scripts:${SGLANG_SRC:-$PWD/src/sglang}/python:$PWD/src/SpecForge"
if [[ -d "$PWD/env/sm120/flashinfer_jit_cache/providers/sm120f" ]]; then
  export PYTHONPATH="$PWD/env/sm120:$PYTHONPATH"
fi
export HF_HOME="$PWD/.hf" HF_HUB_OFFLINE=1 UV_CACHE_DIR="$PWD/.uv-cache"
export TMPDIR="$PWD/tmp" XDG_CACHE_HOME="$PWD/.cache" PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
export MAX_JOBS=6 TORCH_CUDA_ARCH_LIST="12.0" TOKENIZERS_PARALLELISM=false
export SGLANG_CACHE_DIR="$PWD/.cache/sglang"
unset Q4_CJK_TAPS SGLANG_RUST_SERVER
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$HF_HOME" work logs
