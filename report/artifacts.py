"""Local deterministic build outputs. Never clean an unrecognized or edited file."""
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CACHE = ROOT / ".run/report-cache"
os.environ["MPLCONFIGDIR"] = str(CACHE / "matplotlib")
os.environ["MPLBACKEND"] = "Agg"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_svg(fig, path):
    """Keep Matplotlib's multiline path data stable under text-file checks."""
    fig.savefig(path, metadata={"Date": None, "Creator": "Qwen4 DFlash2 CJK"})
    path.write_bytes(re.sub(rb"[ \t]+\n", b"\n", path.read_bytes()))


def safe_text(s):
    if re.search(r"(?i)/(?:Users|home|root|private|tmp)/|(?:^|\s)\.run/|"
                 r"(?:hf_|sk-|gh[pousr]_|github_pat_)[\w-]{16,}|"
                 r"https?://[^/\s]+@|(?:password|access_token|api_key)\s*[=:]", s):
        raise ValueError("private path or credential-like string in report material")
    return s


def write_outputs(out, manifest, staged, provenance):
    """Install only validated assets. Write the checksum marker last."""
    files = {p.name: sha(p) for p in sorted(staged.iterdir()) if p.is_file()}
    if not files or manifest in files:
        raise ValueError("empty or inconsistent build")
    record = dict(tool="qwen4-dflash2-cjk/report", **provenance, files=files)
    serialized = json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False)
    (staged / manifest).write_text(safe_text(serialized) + "\n", encoding="utf-8")
    for name in (*files, manifest):
        (staged / name).replace(out / name)
    return files


def clean(out, manifest, allowed):
    marker = out / manifest
    if not marker.exists():
        return []
    record = json.loads(marker.read_text(encoding="utf-8"))
    files = record["files"]
    if (record.get("tool") != "qwen4-dflash2-cjk/report" or not files or
            any(not re.fullmatch(allowed, name) for name in files)):
        raise ValueError("unknown manifest, refusing to clean")
    for name, checksum in files.items():
        path = out / name
        if path.is_symlink() or (path.exists() and sha(path) != checksum):
            raise ValueError(f"refusing to remove changed output {name}")
    for name in files:
        (out / name).unlink(missing_ok=True)
    marker.unlink()
    return [*files, manifest]


def staging(out):
    out.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=out, prefix=".build-")
