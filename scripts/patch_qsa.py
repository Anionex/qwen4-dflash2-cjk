"""Apply the pinned SGLang QSA ring patch to a stopped evaluation checkout.

The six runtime files are disjoint from both feature capture and DMTP.
Use --check to test copies, --verify to check the live source, or --revert
to restore the six original files. See patches/qsa-55678.md.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


PATCHES = Path(__file__).resolve().parents[1] / "patches"
MANIFEST_SHA256 = "4997ac0f761f4c3d628e4e58a83d3c1ee1237f330ed977fb30fe1c136d22dfc9"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def manifest():
    file = PATCHES / "qsa-55678.json"
    if sha(file) != MANIFEST_SHA256:
        raise ValueError("QSA manifest changed")
    lock = json.loads(file.read_bytes())
    if sha(PATCHES / "qsa-55678.patch") != lock["patch_sha256"]:
        raise ValueError("QSA patch changed")
    return lock


def verify(root, state="after"):
    for name, hashes in manifest()["files"].items():
        path = root / name
        if path.is_symlink() or sha(path) != hashes[state]:
            raise ValueError(f"unexpected {state} file {name}, sha256={sha(path)}")


def install(source, *, check=False, revert=False):
    files = manifest()["files"]
    before, after = ("after", "before") if revert else ("before", "after")
    if all(sha(source/name) == spec[after] for name, spec in files.items()):
        verify(source, after)
        return "already verified"
    verify(source, before)
    with tempfile.TemporaryDirectory(prefix="qsa-stage-") as tmp:
        stage = Path(tmp).resolve()
        for name in files:
            (stage/name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source/name, stage/name)
        cmd = ["git", "apply", "--no-index", "--whitespace=nowarn"]
        if revert:
            cmd.append("--reverse")
        subprocess.run(cmd + ["-"], input=(PATCHES/"qsa-55678.patch").read_bytes(),
                       cwd=stage, env=dict(os.environ, GIT_CEILING_DIRECTORIES=str(stage.parent)),
                       check=True, timeout=60)
        verify(stage, after)
        for name in files:
            compile((stage/name).read_bytes(), name, "exec")
        if check:
            return "staged and verified"
        verify(source, before)
        # Prepare all replacements on the destination filesystem before publishing any.
        with tempfile.TemporaryDirectory(dir=source, prefix=".qsa-") as scratch:
            pending = Path(scratch)
            for name in files:
                (pending/name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(stage/name, pending/name)
            verify(pending, after)
            for name in files:
                (pending/name).replace(source/name)
    verify(source, after)
    return "reverted" if revert else "installed"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--revert", action="store_true")
    args = p.parse_args()
    if args.verify:
        verify(args.source)
        action = "verified"
    else:
        action = install(args.source, check=args.check, revert=args.revert)
    lock = manifest()
    print(json.dumps(dict(action=action, engine=lock["engine"], head=lock["pr_head"],
                          patch_sha256=lock["patch_sha256"], files=len(lock["files"]))))


if __name__ == "__main__":
    main()
