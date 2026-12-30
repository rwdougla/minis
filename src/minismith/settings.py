"""Record how every output file was made, in settings.json next to it."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

from .models import vendor_dir

FILE_NAME = "settings.json"


def load(folder: Path) -> dict:
    try:
        entries = json.loads((folder / FILE_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return entries if isinstance(entries, dict) else {}


def record(output: Path, source: Path, **values) -> None:
    """Add or replace the entry for one output file."""
    source = source.resolve()
    entry = {
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "source": str(source),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        **values,
    }
    if source.parent != output.parent.resolve():
        # Made from a file in another output folder: bring its history along.
        origin = load(source.parent).get(source.name)
        if origin:
            entry["source_settings"] = origin
    entries = load(output.parent) | {output.name: entry}
    target = output.parent / FILE_NAME
    partial = target.with_name(FILE_NAME + ".tmp")
    partial.write_text(json.dumps(entries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(partial, target)


def tools(graph: dict) -> dict:
    """Model files and sampler steps used by a graph, and the ComfyUI commit."""
    values = [v for node in graph.values() for v in node["inputs"].values()]
    try:
        commit = (vendor_dir() / "ComfyUI" / ".git" / "HEAD").read_text().strip()
    except OSError:
        commit = None
    return {
        "steps": [node["inputs"]["steps"] for node in graph.values() if "steps" in node["inputs"]],
        "models": sorted({v for v in values if isinstance(v, str) and v.endswith(".safetensors")}),
        "comfyui_commit": commit,
    }
