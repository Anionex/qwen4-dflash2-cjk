"""Apply the pinned Qwen4 DMTP port after patch_sglang.py on a stopped engine.

The source tree is the SGLang checkout containing python/sglang/srt.
--check stages the patch on copies and verifies the resulting files.
--verify checks an already patched engine. See patches/dmtp-55468.md.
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
MANIFEST_SHA256 = "e64e6b797487ba509f51f809f5af5fbbea04aca4b30447e3fb26254756ea6dc7"


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest() if file.is_file() else None


def manifest():
    path = PATCHES/"dmtp-55468.json"
    if sha(path) != MANIFEST_SHA256:
        raise ValueError("DMTP source manifest changed")
    return json.loads(path.read_text())


def verify(root, state="after"):
    for relative, spec in manifest()["files"].items():
        path = root / relative
        if path.is_symlink() or sha(path) != spec[state]:
            raise ValueError(f"unexpected {state} source at {path}, sha256={sha(path)}")


def install(source, *, check=False, revert=False):
    lock = manifest()
    patch = PATCHES/"dmtp-55468.patch"
    if sha(patch) != lock["patch_sha256"]:
        raise ValueError("DMTP patch changed")
    before, after = ("after", "before") if revert else ("before", "after")
    if all(sha(source / name) == spec[after] for name, spec in lock["files"].items()):
        verify(source, after)
        return "already verified"
    verify(source, before)
    with tempfile.TemporaryDirectory(prefix="dmtp-stage-") as tmp:
        stage = Path(tmp)
        for name in lock["files"]:
            (stage/name).parent.mkdir(parents=True, exist_ok=True)
            if (source/name).is_file():
                shutil.copy2(source/name, stage/name)
        cmd = ["git", "apply", "--no-index", "--whitespace=nowarn"]
        if revert:
            cmd.append("--reverse")
        subprocess.run(cmd + ["-"], input=patch.read_bytes(), cwd=stage, check=True,
                       env=dict(os.environ, GIT_CEILING_DIRECTORIES=str(stage.parent)))
        verify(stage, after)
        for name in lock["files"]:
            if (stage/name).is_file():
                compile((stage/name).read_bytes(), name, "exec")
        if check:
            return "staged and verified"
        verify(source, before)
        for name, spec in lock["files"].items():
            dst = source/name
            if spec[after] is None:
                # Only the new DMTP module is absent from the pinned original.
                dst.unlink()
            else:
                with tempfile.NamedTemporaryFile(dir=dst.parent, delete=False) as writer:
                    pending = Path(writer.name)
                shutil.copy2(stage/name, pending)
                pending.replace(dst)
    verify(source, after)
    return "reverted" if revert else "installed"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--revert", action="store_true")
    a = p.parse_args()
    if a.verify:
        verify(a.source)
        action = "verified"
    else:
        action = install(a.source, check=a.check, revert=a.revert)
    lock = manifest()
    print(json.dumps(dict(action=action, engine=lock["engine"], head=lock["pr_head"],
                          patch_sha256=lock["patch_sha256"], files=len(lock["files"]))))


if __name__ == "__main__":
    main()
