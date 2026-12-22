"""The video model picked in Settings, remembered across launches."""

from __future__ import annotations

import json
import logging
from pathlib import Path

log = logging.getLogger(__name__)

SELECTION_PATH = Path.home() / ".ltx-desktop" / "selected_model.json"


def load() -> str | None:
    """Return the saved HF repo ID or local pack directory, or None."""
    try:
        repo = json.loads(SELECTION_PATH.read_text())["repo"]
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError) as e:
        log.warning("Ignoring unreadable model selection %s: %s", SELECTION_PATH, e)
        return None
    return repo if isinstance(repo, str) and repo else None


def save(repo: str | None) -> None:
    """Save the selection (None forgets it). A write error is logged, never raised."""
    try:
        SELECTION_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = SELECTION_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps({"repo": repo}))
        tmp.replace(SELECTION_PATH)
    except OSError as e:
        log.warning("Could not save the model selection to %s: %s", SELECTION_PATH, e)
