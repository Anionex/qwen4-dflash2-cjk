"""Isolate the effect of atomic NVFP4 MoE reductions in a separate engine copy."""
import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile

RELATIVE = "layers/moe/fused_moe_triton/fused_marlin_moe.py"
BEFORE = "793b34d9c4deb57a6691313c6627634679823355d73b32683d4d973a5811f722"
AFTER = "422fa817f57a8202bff97ed0a2cb90ab83c843bc7ddab0923fdbba662a9f770f"
ORIGINAL = b") and not (is_mxfp4_marlin or is_mxfp8_marlin)\n"
MODIFIED = b") and not (is_mxfp4_marlin or is_mxfp8_marlin or is_nvfp4_marlin)\n"


def stamp(file):
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    if digest not in (BEFORE, AFTER):
        raise ValueError("unknown fused Marlin MoE implementation")
    return digest


def prepare(src, dest):
    """Leave both the original evaluation and training checkouts untouched."""
    path = Path("python/sglang/srt") / RELATIVE
    if dest.exists() or dest.resolve().is_relative_to(src.resolve()):
        raise ValueError("expected a fresh sibling directory")
    if stamp(src / path) != BEFORE:
        raise ValueError("already patched source")
    original = (src / path).read_bytes()
    if original.count(ORIGINAL) != 1:
        raise ValueError("unexpected NVFP4 reduction predicate")
    with tempfile.TemporaryDirectory(dir=dest.parent) as d:
        stage = Path(d) / "engine"
        shutil.copytree(src / "python", stage / "python",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        (stage / path).write_bytes(original.replace(ORIGINAL, MODIFIED))
        if stamp(stage / path) != AFTER:
            raise ValueError("incorrect Marlin patch")
        stage.rename(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.destination)
    print(RELATIVE, AFTER)
