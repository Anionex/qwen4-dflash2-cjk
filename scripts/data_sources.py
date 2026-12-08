"""Pin publicly accessible training-only prompt sources. Requires Python 3.11+."""

import hashlib
import json
from pathlib import Path
import subprocess
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".run/data/source"
SOURCES = json.loads((ROOT / "data/sources.json").read_text())


def file_sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(key):
    spec = SOURCES[key]
    dest = CACHE / (key + Path(spec["file"]).suffix)
    return fetch_file(spec, dest)


def fetch_file(spec, dest):
    """Fetch only fixed revisions and accept a cached file only after rehashing."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if dest.stat().st_size == spec["bytes"] and file_sha256(dest) == spec["sha256"]:
            return dest
        raise ValueError(f"{dest} does not match the published checksum")
    part = dest.with_name(dest.name + ".part")
    url = "https://huggingface.co/datasets/{repo}/resolve/{revision}/{file}".format(**spec)
    subprocess.run(
        [
            "curl",
            "-fsSL",
            "--retry",
            "2",
            "--connect-timeout",
            "15",
            "--max-time",
            "600",
            "--retry-max-time",
            "700",
            "-o",
            str(part),
            url,
        ],
        check=True,
        timeout=1350,
    )
    if part.stat().st_size != spec["bytes"] or file_sha256(part) != spec["sha256"]:
        raise ValueError(f"download mismatch: {dest.name}")
    part.replace(dest)
    return dest


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as workers:
        for path in workers.map(download, SOURCES):
            print(path.name, path.stat().st_size, file_sha256(path), flush=True)
