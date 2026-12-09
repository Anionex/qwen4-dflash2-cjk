#!/bin/bash
# Four independent processes. Each completion marker is validated before reuse.
set -euo pipefail
cd "$(dirname "$0")/.."
export SGLANG_SRC="$PWD/src/sglang-eval"
source scripts/env.sh
split=${1:?validation or test}
out=${2:?a separate experiment directory}
draft=${3:?selected serving directory or frozen draft}
extra=()
case "$split" in
    validation) extra+=(--preset "${4:-configs/engine-study.json}") ;;
    test) extra+=(--acceptance "${4:?freeze.py assemble output directory}") ;;
    *) exit 2 ;;
esac
mkdir -p "$out/measure"
for cell in plain/incoai optimized/candidate optimized/incoai plain/candidate; do
    arm=${cell%/*}
    mode=${cell#*/}
    dir="$out/$arm"
    mkdir -p "$dir"
    if [[ -s work/runtime-auto/.target-verified.json ]]; then
        cp -n work/runtime-auto/.target-verified.json "$dir/"
    fi
    echo "$(date -Is) starting $cell"
    if [[ ! -s "$out/$cell/greedy/complete.json" ]]; then
        python scripts/measure.py "$out/measure/$arm-$mode-$(date +%s).json" python scripts/engine_study.py \
            --split "$split" --out "$out" --mode "$mode" --arm "$arm" --draft "$draft" "${extra[@]}"
    fi
    python - "$out/$cell/greedy" "$split" <<'PY'
from pathlib import Path
import sys
from bench_report import completed, summarize
p=Path(sys.argv[1])
m,r=completed(p)
if m["split"] != sys.argv[2] or len(r)!=(200 if sys.argv[2]=='test' else 98)*3:
    raise ValueError("incorrect experiment inventory")
print(m["mode"],len(r),"measured requests")
if m["split"]=="validation":
    s=summarize([v for v in r.values() if v["lang"]=="zh"])
    print("Chinese validation",s["tokens_s"],s["al"])
PY
    echo "$(date -Is) completed $cell"
done
for arm in plain optimized; do
    python scripts/echo_audit.py "$out/$arm" --public-only --min-span 16 --out "$out/$arm/echo.json"
done
python - "$out" <<'PY'
import sys
import tempfile
from pathlib import Path
from bench import load, sha
from bench_report import public_copy
from common import atomic_json
from cover_qsa import audit
root=Path(sys.argv[1])
temp=tempfile.TemporaryDirectory(dir=root)
stage=Path(temp.name)/"public"
for arm in ("plain","optimized"):
    path=root/arm
    public=stage/arm
    data=load(path/"echo.json")
    if data["long_echo_questions"] or not data["public_only"]:
        raise ValueError("inspect public overlap before exporting predictions")
    public_copy(path,public,["incoai","candidate"],"greedy")
    atomic_json(public/"echo.json", data)
    for mode in ("incoai","candidate"):
        trace=path/mode/"coverage.jsonl"
        if trace.exists():
            info=audit(trace, public/mode/"greedy/raw.jsonl")
            atomic_json(public/mode/"routes.json",info)
            (public/mode/"coverage.jsonl").write_bytes(trace.read_bytes())
        dynamic=path/mode/"verify.jsonl"
        if dynamic.exists():
            import subprocess
            dest=public/mode
            subprocess.run([sys.executable,"scripts/dynamic_audit.py","--trace",dynamic,
                            "--raw",dest/"greedy/raw.jsonl","--out",dest/"physical.json"],check=True)
            (dest/"verify.jsonl").write_bytes(dynamic.read_bytes())
if (root/"public").exists():
    for f in stage.rglob("*"):
        if f.is_file() and sha(f)!=sha(root/"public"/f.relative_to(stage)):
            raise ValueError("published study evidence changed")
else:
    stage.rename(root/"public")
temp.cleanup()
PY
python scripts/engine_factorial.py --root "$out/public" --out "$out/public/factorial.json"
