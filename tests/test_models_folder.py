"""Models can live in a folder the user chooses, for example on an external drive."""

from __future__ import annotations

import os
from pathlib import Path

import main
import models_folder
import pytest
from engine import local_models
from engine.model_download_manager import ModelDownloadManager
from fastapi.testclient import TestClient
from huggingface_hub import constants, try_to_load_from_cache

REPO = "dgrauet/ltx-2.3-mlx-q4"
URL = "/api/v1/models/folder"
client = TestClient(main.app)


@pytest.fixture(autouse=True)
def _isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    default = tmp_path / "default" / "hub"
    monkeypatch.setattr(models_folder, "DEFAULT", default)
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(default))
    monkeypatch.setattr(local_models, "REGISTRY_PATH", tmp_path / "local_models.json")
    monkeypatch.setattr(main, "model_download_manager", ModelDownloadManager())
    monkeypatch.setattr(main, "selected_video_model", None)

    # If a guard is missing, the request goes on: it must not download a real model.
    async def refuse(*args, **kwargs) -> None:
        raise AssertionError("download or subprocess started")

    monkeypatch.setattr(main, "_run_download", refuse)
    monkeypatch.setattr("asyncio.create_subprocess_exec", refuse)


@pytest.fixture
def drive(tmp_path: Path) -> Path:
    folder = tmp_path / "drive"
    folder.mkdir()
    return folder


def _cached_model(hub: Path, repo: str = REPO, sha: str = "abc") -> Path:
    """A downloaded model, laid out as the Hub library does. Returns its snapshot."""
    root = hub / ("models--" + repo.replace("/", "--"))
    snapshot = root / "snapshots" / sha
    snapshot.mkdir(parents=True)
    (root / "refs").mkdir(exist_ok=True)
    (root / "refs" / "main").write_text(sha)
    (snapshot / "embedded_config.json").write_text("{}")
    (snapshot / "transformer-distilled.safetensors").write_bytes(b"x")
    return snapshot


def _put(path: Path | None):
    return client.put(URL, json={"path": str(path) if path else None})


def _models() -> dict:
    return client.get("/api/v1/models").json()


# --- choosing the folder ---


def test_models_of_the_chosen_folder_are_used(drive: Path) -> None:
    snapshot = _cached_model(drive)
    assert _models()["selected_video_model"] is None
    assert _put(drive).is_success
    body = _models()
    assert body["selected_video_model"] == REPO
    assert body["models_folder"] == str(drive)
    assert body["models_folder_available"] and not body["models_folder_is_default"]
    assert try_to_load_from_cache(REPO, "embedded_config.json") == str(
        snapshot / "embedded_config.json"
    )
    assert os.environ["HF_HUB_CACHE"] == str(drive)  # what the generation subprocess inherits


@pytest.mark.parametrize("picked", ["", "hub", "hub/models--dgrauet--ltx-2.3-mlx-q4"])
def test_any_level_of_an_existing_cache_can_be_picked(drive: Path, picked: str) -> None:
    _cached_model(drive / "hub")
    assert _put(drive / picked).is_success
    assert models_folder.current() == drive / "hub"


def test_choice_survives_a_restart(drive: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _put(drive)
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(models_folder.DEFAULT))
    monkeypatch.setattr(main.history_store, "seed_from_existing_files", lambda: 0)
    with TestClient(main.app):
        assert models_folder.current() == drive


def test_back_to_the_default(drive: Path) -> None:
    _put(drive)
    assert _put(None).is_success
    body = _models()
    assert body["models_folder"] == str(models_folder.DEFAULT)
    assert body["models_folder_is_default"] and body["models_folder_available"]
    assert models_folder.load() is None


def test_unusable_folder_is_refused_and_changes_nothing(drive: Path, tmp_path: Path) -> None:
    assert _put(tmp_path / "nope").status_code == 400
    drive.chmod(0o500)
    try:
        answer = _put(drive)
    finally:
        drive.chmod(0o700)
    assert answer.status_code == 400 and "write" in answer.json()["detail"]
    assert models_folder.current() == models_folder.DEFAULT


def test_refused_during_a_download(drive: Path) -> None:
    main.model_download_manager.start_download("d", "ltx-2.3-mlx-q4")
    assert _put(drive).status_code == 409
    assert models_folder.current() == models_folder.DEFAULT


def test_corrupt_setting_means_default() -> None:
    models_folder.SETTING_PATH.parent.mkdir(parents=True, exist_ok=True)
    for text in ("{", "[]", '{"path": 3}'):
        models_folder.SETTING_PATH.write_text(text)
        assert models_folder.load() is None


def test_size_and_deletion_follow_the_folder(drive: Path) -> None:
    snapshot = _cached_model(drive)
    _put(drive)
    assert client.delete("/api/v1/models/ltx-2.3-mlx-q4").is_success
    assert not snapshot.exists()


# --- drive unplugged ---


def test_unplugged_drive_never_downloads_elsewhere(drive: Path) -> None:
    _put(drive)
    drive.rmdir()
    assert _models()["models_folder_available"] is False
    for url, body in (
        ("/api/v1/models/download", {"model_id": "ltx-2.3-mlx-q4"}),
        ("/api/v1/generate/text-to-video", {"prompt": "x"}),
    ):
        answer = client.post(url, json=body)
        assert answer.status_code == 409, url
        assert str(drive) in answer.json()["detail"]
    assert not drive.exists()
    assert models_folder.load() == drive  # used again once the drive is back


def test_unplugged_local_pack_does_not_break_the_list(
    drive: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = _cached_model(drive)
    entry = local_models.register(snapshot)
    monkeypatch.setattr(main, "selected_video_model", entry["path"])
    assert _models()["selected_video_model"] == entry["path"]
    drive.rename(drive.with_name("unplugged"))
    body = _models()
    assert body["selected_video_model"] is None
    assert not any(m["downloaded"] for m in body["models"])


def test_deletion_survives_files_that_vanish(drive: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """exFAT: the system removes ``._x`` with ``x``, before rmtree gets to it."""
    snapshot = _cached_model(drive)
    (snapshot / "._embedded_config.json").write_bytes(b"")
    _put(drive)
    unlink = os.unlink

    def unlink_with_companion(path, *, dir_fd=None):
        unlink(path, dir_fd=dir_fd)
        if path in ("embedded_config.json", "._embedded_config.json"):
            raise FileNotFoundError(path)

    monkeypatch.setattr(os, "unlink", unlink_with_companion)
    assert client.delete("/api/v1/models/ltx-2.3-mlx-q4").is_success
    assert not snapshot.exists()


# --- "Add Local Model Folder" on a Hugging Face cache ---


@pytest.mark.parametrize("level", [0, 1, 2])
def test_cached_model_is_accepted_at_any_level(tmp_path: Path, level: int) -> None:
    snapshot = _cached_model(tmp_path)
    picked = [snapshot, *snapshot.parents][level]
    entry = local_models.register(picked)
    assert entry["path"] == str(snapshot.resolve())
    assert entry["name"] == "ltx-2.3-mlx-q4"  # not the commit hash


def test_current_revision_wins_over_an_older_one(tmp_path: Path) -> None:
    _cached_model(tmp_path, sha="old")
    current = _cached_model(tmp_path, sha="new")
    os.utime(current, (1, 1))
    assert local_models.validate_pack(current.parent.parent) == current.resolve()


def test_versioned_transformer_is_accepted(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "transformer-distilled-1.1.safetensors").write_bytes(b"x")
    assert local_models.validate_pack(tmp_path) == tmp_path.resolve()


def test_whole_cache_points_to_the_right_setting(tmp_path: Path) -> None:
    _cached_model(tmp_path / "hub")
    for picked in (tmp_path, tmp_path / "hub"):
        with pytest.raises(ValueError, match="Models Folder"):
            local_models.validate_pack(picked)
