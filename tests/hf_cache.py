"""Fake Hugging Face cache for the tests: real folders, empty files."""

from __future__ import annotations

from pathlib import Path

from engine import model_files
from huggingface_hub import constants

SHA = "abc"


def put(repo: str, *names: str, sha: str = SHA) -> Path:
    """Add files to a repo of the current cache. Returns its snapshot."""
    root = Path(constants.HF_HUB_CACHE) / ("models--" + repo.replace("/", "--"))
    snapshot = root / "snapshots" / sha
    snapshot.mkdir(parents=True, exist_ok=True)
    (root / "refs").mkdir(exist_ok=True)
    (root / "refs" / "main").write_text(sha)
    for name in names:
        (snapshot / name).touch()
    return snapshot


def put_video_model(repo: str, *parts: str) -> Path:
    """Add a complete video model, with the parts that are downloaded on demand."""
    names = [name for part in ("", *parts) for name in model_files._FILES[repo][part]]
    snapshot = put(repo, *names)
    (snapshot / "config.json").write_text("{}")
    return snapshot
