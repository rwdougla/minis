"""Download and verify model weights listed in models.toml.

Standard library only, so `make models` works before any virtualenv exists.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tomllib
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CHUNK = 8 * 1024 * 1024
PARALLEL = 4


def vendor_dir() -> Path:
    configured = os.environ.get("MINISMITH_VENDOR_DIR")
    if configured:
        return Path(configured).expanduser()
    cache = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(cache) / "minismith"


def load_manifest(path: Path = REPO_ROOT / "models.toml") -> list[dict]:
    with open(path, "rb") as f:
        return tomllib.load(f)["model"]


def target_path(model: dict) -> Path:
    return vendor_dir() / "data" / "models" / model["folder"] / Path(model["path"]).name


def is_present(model: dict) -> bool:
    # Files are only renamed into place after their hash is checked.
    target = target_path(model)
    return target.exists() and target.stat().st_size == model["size"]


def missing(group: str) -> list[dict]:
    return [m for m in load_manifest() if m["group"] == group and not is_present(m)]


def fetch(model: dict) -> None:
    """Download one file, resuming a partial one, and hash it on the way."""
    target = target_path(model)
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    url = f"https://huggingface.co/{model['repo']}/resolve/{model['revision']}/{model['path']}"
    size = model["size"]

    digest = hashlib.sha256()
    done = 0
    if part.exists():
        with open(part, "rb") as f:
            while chunk := f.read(CHUNK):
                digest.update(chunk)
                done += len(chunk)

    failures = 0
    while done < size:
        request = urllib.request.Request(url, headers={"Range": f"bytes={done}-"})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                if response.status != 206:  # Range ignored: the whole file is coming
                    digest, done = hashlib.sha256(), 0
                with open(part, "ab" if done else "wb") as f:
                    while chunk := response.read(CHUNK):
                        f.write(chunk)
                        digest.update(chunk)
                        done += len(chunk)
            if done < size:
                raise ConnectionError("connection closed early")
        except OSError as error:  # includes URLError and timeouts
            failures += 1
            if failures == 5:
                raise SystemExit(f"Could not download {url} ({error}). Run the same command again to resume.")
            print(f"  {target.name}: interrupted ({error}); resuming", flush=True)

    if done != size or digest.hexdigest() != model["sha256"]:
        part.unlink()
        raise SystemExit(f"Checksum mismatch for {url}; deleted the download.")
    part.rename(target)


def download(group: str) -> None:
    todo = missing(group)
    if not todo:
        print(f"All '{group}' models are present.")
        return
    need = sum(m["size"] for m in todo)
    vendor_dir().mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(vendor_dir()).free
    if need > free:
        raise SystemExit(f"Need {need / 1e9:.0f} GB but only {free / 1e9:.0f} GB free in {vendor_dir()}")
    print(f"Downloading {len(todo)} files, {need / 1e9:.1f} GB, to {vendor_dir()}", flush=True)
    with ThreadPoolExecutor(PARALLEL) as pool:
        jobs = {pool.submit(fetch, model): model for model in todo}
        for i, job in enumerate(as_completed(jobs), 1):
            job.result()
            model = jobs[job]
            print(f"[{i}/{len(todo)}] {Path(model['path']).name} ({model['size'] / 1e9:.2f} GB)", flush=True)


def check() -> None:
    try:
        gpu = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        gpu = "none found (an NVIDIA GPU is required)"
    root = vendor_dir()
    existing = next(p for p in (root, *root.parents) if p.exists())
    print(f"GPU:        {gpu}")
    print(f"Vendor dir: {root}")
    print(f"Free disk:  {shutil.disk_usage(existing).free / 1e9:.0f} GB")
    installed = (root / "ComfyUI" / "main.py").exists() and (root / "venv-comfyui").exists()
    print(f"ComfyUI:    {'installed' if installed else 'missing (make comfyui)'}")
    for group, target in (("core", "models"), ("refine", "models-refine")):
        gone = missing(group)
        state = "ready" if not gone else f"{len(gone)} missing (make {target})"
        print(f"Models:     {group}: {state}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", nargs="?", default="core", choices=["core", "refine"])
    parser.add_argument("--check", action="store_true", help="report what is installed")
    args = parser.parse_args()
    check() if args.check else download(args.group)
