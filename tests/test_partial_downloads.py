"""What an interrupted download leaves on disk is deleted, but never the file of a running one."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from hf_cache import put
from huggingface_hub import constants

from engine.model_download_manager import ModelDownloadManager

GEMMA, GEMMA_ID = "mlx-community/gemma-3-12b-it-4bit", "gemma-3-12b-it-4bit"
Q4 = "dgrauet/ltx-2.3-mlx-q4"
ETAG = "76a397731d97"
DEAD, OLD = f"{ETAG}.91fa965c.incomplete", f"{ETAG}.incomplete"
# Another process, as when ``hf download`` runs in a terminal
HOLD = """
import sys
from huggingface_hub.utils import WeakFileLock
with WeakFileLock(sys.argv[1]):
    print("locked", flush=True)
    sys.stdin.read()
"""


def _partial(repo: str, name: str) -> Path:
    path = put(repo).parent.parent / "blobs" / name
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(b"x" * 1000)
    return path


def _start_download(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run a download up to the call of the library, which fails here."""

    def refuse(**kwargs: object) -> None:
        raise ConnectionError("no network")

    monkeypatch.setattr("huggingface_hub.snapshot_download", refuse)
    manager = ModelDownloadManager()
    manager.start_download("d", GEMMA_ID)
    with pytest.raises(ConnectionError):
        manager.download_model("d", GEMMA_ID)


def test_a_new_download_deletes_what_earlier_ones_left(monkeypatch: pytest.MonkeyPatch) -> None:
    left = [_partial(GEMMA, DEAD), _partial(GEMMA, OLD)]
    complete, other_repo = _partial(GEMMA, ETAG), _partial(Q4, DEAD)
    _start_download(monkeypatch)
    assert not any(path.exists() for path in left)
    assert complete.exists() and other_repo.exists()


def test_startup_deletes_only_what_nothing_can_resume() -> None:
    dead = [_partial(GEMMA, DEAD), _partial(Q4, DEAD)]
    kept = [_partial(GEMMA, OLD), _partial(GEMMA, ETAG), _partial("someone/else", DEAD)]
    ModelDownloadManager().delete_interrupted_downloads()
    assert not any(path.exists() for path in dead)
    assert all(path.exists() for path in kept)


def test_the_file_of_a_running_download_is_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    writing = _partial(GEMMA, DEAD)
    dead = _partial(GEMMA, "cbb7082a808f.0c42e988.incomplete")
    lock = Path(constants.HF_HUB_CACHE) / ".locks" / writing.parent.parent.name / f"{ETAG}.lock"
    lock.parent.mkdir(parents=True)
    with subprocess.Popen(
        [sys.executable, "-c", HOLD, str(lock)], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as other:
        assert other.stdout is not None and other.stdout.readline() == b"locked\n"
        ModelDownloadManager().delete_interrupted_downloads()
        _start_download(monkeypatch)
        assert writing.exists() and not dead.exists()
    ModelDownloadManager().delete_interrupted_downloads()
    assert not writing.exists()


def test_a_file_that_cannot_be_deleted_does_not_stop_the_download(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    partial = _partial(GEMMA, DEAD)
    partial.parent.chmod(0o500)
    try:
        _start_download(monkeypatch)  # reaches the library
        ModelDownloadManager().delete_interrupted_downloads()
    finally:
        partial.parent.chmod(0o700)
    assert partial.exists()
