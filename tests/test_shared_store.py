"""Deleting a model whose files are in the store shared by all repos (``hub/blobs``).

Recent ``hf`` versions put large files there, and leave a link in the ``blobs`` of each repo.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from engine.model_download_manager import ModelDownloadManager
from hf_cache import put, put_shared, put_video_model
from huggingface_hub import constants

Q4, Q4_ID = "dgrauet/ltx-2.3-mlx-q4", "ltx-2.3-mlx-q4"
Q8, Q8_ID = "dgrauet/ltx-2.3-mlx-q8", "ltx-2.3-mlx-q8"
DEV = "transformer-dev.safetensors"
OWN, SHARED = 3_000_000, 50_000_000
HASH = "c1" + "f" * 62


def _on_disk() -> int:
    """Bytes of the real files of the whole cache; links and the manifests count for nothing."""
    files = [f for f in Path(constants.HF_HUB_CACHE).rglob("*") if f.suffix != ".refs"]
    return sum(f.lstat().st_size for f in files if f.is_file() and not f.is_symlink())


def _put_own(repo: str) -> None:
    """A file stored in the repo itself, as every file was before the shared store."""
    snapshot = put_video_model(repo)
    blob = snapshot.parent.parent / "blobs" / "123"
    blob.parent.mkdir(exist_ok=True)
    with blob.open("wb") as f:
        f.truncate(OWN)
    (snapshot / "vocoder.safetensors").unlink()
    (snapshot / "vocoder.safetensors").symlink_to("../../blobs/123")


def _delete(model_id: str) -> tuple[int, int]:
    """Bytes reported as freed, and bytes really recovered. Nothing may be left of the repo."""
    before = _on_disk()
    freed = ModelDownloadManager().delete_model(model_id)
    assert not list(Path(constants.HF_HUB_CACHE).glob(f"models--*{model_id}"))
    return round(freed * 1e9), before - _on_disk()


def test_old_layout() -> None:
    _put_own(Q4)
    reported, recovered = _delete(Q4_ID)
    assert reported == recovered >= OWN


def test_file_used_by_one_repo_is_removed() -> None:
    put_video_model(Q4)
    shared = put_shared(Q4, DEV, HASH, SHARED)
    reported, recovered = _delete(Q4_ID)
    assert not shared.exists()
    assert reported == recovered >= SHARED


def test_file_used_by_two_repos_goes_with_the_last_one() -> None:
    for repo in (Q4, Q8):
        put_video_model(repo)
        shared = put_shared(repo, DEV, HASH, SHARED)

    reported, recovered = _delete(Q4_ID)
    assert (put(Q8) / DEV).stat().st_size == SHARED
    assert reported == recovered < SHARED

    reported, recovered = _delete(Q8_ID)
    assert not shared.exists()
    assert reported == recovered >= SHARED


def test_mixed_layout() -> None:
    _put_own(Q4)
    put_shared(Q4, DEV, HASH, SHARED)
    reported, recovered = _delete(Q4_ID)
    assert reported == recovered >= OWN + SHARED


def test_file_with_unknown_users_is_kept_and_not_counted() -> None:
    """Without its manifest, nothing tells whether another repo uses the file."""
    _put_own(Q4)
    shared = put_shared(Q4, DEV, HASH, SHARED)
    shared.with_name(f"{HASH}.refs").unlink()
    reported, recovered = _delete(Q4_ID)
    assert shared.exists()
    assert OWN <= reported == recovered < SHARED


def test_model_moved_without_the_store_can_be_deleted() -> None:
    _put_own(Q4)
    put_shared(Q4, DEV, HASH, SHARED).unlink()  # its link is now broken
    reported, recovered = _delete(Q4_ID)
    assert reported == recovered >= OWN


def test_exfat_companion_files(monkeypatch: pytest.MonkeyPatch) -> None:
    """exFAT: the system removes ``._x`` with ``x``, so a listed file can already be gone."""
    _put_own(Q4)
    shared = put_shared(Q4, DEV, HASH, SHARED)
    blobs = put(Q4).parent.parent / "blobs"
    for blob in list(blobs.iterdir()):
        (blobs / f"._{blob.name}").write_bytes(b"\x00\x05\x16\x07\xb0")
    unlink, remove = os.unlink, os.remove

    def with_companion(delete):
        def wrapper(path, *, dir_fd=None):
            delete(path, dir_fd=dir_fd)
            folder, name = os.path.split(os.fspath(path))
            if not name.startswith("._"):
                try:
                    unlink(os.path.join(folder, f"._{name}"), dir_fd=dir_fd)
                except FileNotFoundError:
                    pass
        return wrapper

    monkeypatch.setattr(os, "unlink", with_companion(unlink))
    monkeypatch.setattr(os, "remove", with_companion(remove))
    ModelDownloadManager().delete_model(Q4_ID)
    assert not shared.exists() and not blobs.parent.exists()
