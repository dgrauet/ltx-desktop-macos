"""User-registered local LTX model packs (directories outside the HF cache).

LTX-2.5 MLX repos are gated and large (47–120 GB); users who converted or
downloaded a pack themselves (e.g. with mlx-forge) register its directory here
instead of re-downloading it. The registry only stores paths — unregistering
never touches the files.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

REGISTRY_PATH = Path.home() / ".ltx-desktop" / "local_models.json"

_CONFIG_FILES = ("embedded_config.json", "config.json")


def _is_pack(directory: Path) -> bool:
    return any((directory / f).is_file() for f in _CONFIG_FILES) and any(
        f.is_file() for f in directory.glob("transformer*.safetensors")
    )


def _snapshots(directory: Path) -> list[Path]:
    """Revisions of a model folder of the HF cache (``models--org--name``), current one first."""
    repo = directory.parent if directory.name == "snapshots" else directory
    try:
        current = (repo / "refs" / "main").read_text().strip()
    except OSError:
        current = ""
    found = [d for d in (repo / "snapshots").glob("*") if d.is_dir()]
    return sorted(found, key=lambda d: (d.name == current, d.stat().st_mtime), reverse=True)


def validate_pack(path: str | Path) -> Path:
    """Return the pack directory in a folder, or raise ValueError explaining what is missing.

    In the HF cache the files are in ``models--org--name/snapshots/<commit>``: any of these three
    levels is accepted.
    """
    directory = Path(path).expanduser().resolve()
    if not directory.is_dir():
        raise ValueError(f"Not a directory: {directory}")
    for candidate in (directory, *_snapshots(directory)):
        if _is_pack(candidate):
            return candidate
    if any(directory.glob("models--*")) or any(directory.glob("hub/models--*")):
        raise ValueError(
            f"{directory} holds several models. Pick one of its models--* folders, or choose this "
            "folder as the Models Folder to use them all."
        )
    raise ValueError(
        f"No LTX model for MLX in {directory}. The folder must contain embedded_config.json (or "
        "config.json) and transformer-*.safetensors. The original Lightricks and ComfyUI files do "
        "not work in this app."
    )


def _pack_name(directory: Path) -> str:
    """Folder name, or the model name for a revision of the HF cache (named after a commit)."""
    repo = directory.parent.parent.name
    if directory.parent.name == "snapshots" and repo.startswith("models--"):
        return repo.split("--")[-1]
    return directory.name


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9.]+", "-", name.lower()).strip("-") or "pack"


def _load() -> list[dict[str, Any]]:
    try:
        data = json.loads(REGISTRY_PATH.read_text())
    except FileNotFoundError:
        return []
    except (OSError, json.JSONDecodeError) as e:
        log.warning("Ignoring unreadable local model registry %s: %s", REGISTRY_PATH, e)
        return []
    return [e for e in data if isinstance(e, dict) and "id" in e and "path" in e]


def _save(entries: list[dict[str, Any]]) -> None:
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = REGISTRY_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(entries, indent=2))
    tmp.replace(REGISTRY_PATH)


def list_local() -> list[dict[str, Any]]:
    """Registered packs as ``{id, name, path}`` dicts (paths may have gone missing)."""
    return _load()


def register(path: str | Path, name: str | None = None) -> dict[str, Any]:
    """Register a pack directory; re-registering the same path returns the existing entry."""
    directory = validate_pack(path)
    entries = _load()
    for entry in entries:
        if entry["path"] == str(directory):
            return entry
    default_name = _pack_name(directory)
    base = f"local-{_slug(default_name)}"
    taken = {e["id"] for e in entries}
    model_id, n = base, 2
    while model_id in taken:
        model_id, n = f"{base}-{n}", n + 1
    entry = {"id": model_id, "name": name or default_name, "path": str(directory)}
    entries.append(entry)
    _save(entries)
    return entry


def unregister(model_id: str) -> bool:
    """Remove a pack from the registry. Returns False if the id is unknown."""
    entries = _load()
    kept = [e for e in entries if e["id"] != model_id]
    if len(kept) == len(entries):
        return False
    _save(kept)
    return True
