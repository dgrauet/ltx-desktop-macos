"""Where models are stored: the Hugging Face cache, or a folder picked in Settings.

A custom folder (for example on an external drive) has the same layout as the cache. It is applied
through ``HF_HUB_CACHE``: in the environment for the generation and training subprocesses, and in
``huggingface_hub.constants``, read at each call, for this process.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from huggingface_hub import constants

log = logging.getLogger(__name__)

SETTING_PATH = Path.home() / ".ltx-desktop" / "models_folder.json"
DEFAULT = Path(constants.HF_HUB_CACHE)


def current() -> Path:
    """The folder in use."""
    return Path(constants.HF_HUB_CACHE)


def is_available() -> bool:
    """False when the chosen folder is missing, usually because its drive is not connected."""
    return current() == DEFAULT or current().is_dir()


def load() -> Path | None:
    """The saved folder, or None for the default."""
    try:
        path = json.loads(SETTING_PATH.read_text())["path"]
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError) as e:
        log.warning("Ignoring unreadable models folder setting %s: %s", SETTING_PATH, e)
        return None
    return Path(path) if isinstance(path, str) and path else None


def apply(folder: Path | None) -> None:
    """Use a folder from now on (None = default), without saving it."""
    path = str(folder or DEFAULT)
    os.environ["HF_HUB_CACHE"] = path
    constants.HF_HUB_CACHE = path


def choose(path: str | None) -> None:
    """Save and use a folder; None goes back to the default.

    Raises:
        ValueError: If the folder cannot hold models.
        OSError: If the setting cannot be saved.
    """
    folder = _hub_folder(Path(path).expanduser()) if path else None
    if folder == DEFAULT:
        folder = None
    if folder is not None:
        if not folder.is_dir():
            raise ValueError(f"Not a folder: {folder}")
        if not os.access(folder, os.W_OK):
            raise ValueError(f"The app cannot write in {folder}.")
    SETTING_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = SETTING_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps({"path": str(folder) if folder else None}))
    tmp.replace(SETTING_PATH)
    apply(folder)


def _hub_folder(folder: Path) -> Path:
    """The folder that holds ``models--*``, when the user picks its parent or one of its models."""
    if folder.name.startswith("models--"):
        return folder.parent
    hub = folder / "hub"
    if any(hub.glob("models--*")) and not any(folder.glob("models--*")):
        return hub
    return folder
