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


def put_shared(repo: str, name: str, digest: str, size: int) -> Path:
    """Add a file kept in the store shared by all repos, as recent ``hf`` versions do.

    Returns the file in the store. It is sparse: it takes no space on the developer's disk.
    """
    snapshot = put(repo)
    root = snapshot.parent.parent
    hub = root.parent
    shared = hub / "blobs" / digest[:2] / digest
    shared.parent.mkdir(parents=True, exist_ok=True)
    (hub / "blobs" / ".huggingface-shared-blobs").write_text("1\n")
    with shared.open("wb") as f:
        f.truncate(size)
    shared.with_name(f"{digest}.lock").touch()
    link = root / "blobs" / f"etag-{digest[:8]}"
    link.parent.mkdir(exist_ok=True)
    link.symlink_to(f"../../blobs/{digest[:2]}/{digest}")
    with shared.with_name(f"{digest}.refs").open("a") as refs:
        refs.write(f"{link.relative_to(hub)}\n")
    (snapshot / name).unlink(missing_ok=True)
    (snapshot / name).symlink_to(f"../../blobs/{link.name}")
    return shared
