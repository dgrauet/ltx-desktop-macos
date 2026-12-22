"""The selected video model survives a restart, and a missing one falls back to a model on disk."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import main
import model_selection
from engine import local_models, mlx_runner, model_download_manager
from job_queue import JobQueue

Q8 = "dgrauet/ltx-2.3-mlx-q8"
Q4 = "dgrauet/ltx-2.3-mlx-q4"


def _forget_process_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main, "selected_video_model", None)
    monkeypatch.setattr(main, "job_queue", JobQueue())  # bound to one event loop, like a process


@pytest.fixture
def cached(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> set[str]:
    """Isolate the user's files; the returned set lists the HF repos that are in the cache."""
    repos: set[str] = set()

    def lookup(repo: str, filename: str) -> str | None:
        return str(tmp_path / repo / filename) if repo in repos else None

    for repo in (Q8, Q4):
        (tmp_path / repo).mkdir(parents=True)
    monkeypatch.setattr(local_models, "REGISTRY_PATH", tmp_path / "home" / "local_models.json")
    monkeypatch.setattr(mlx_runner, "try_to_load_from_cache", lookup)
    monkeypatch.setattr("huggingface_hub.try_to_load_from_cache", lookup)
    monkeypatch.setattr(model_download_manager, "_HF_CACHE", tmp_path / "hf")
    monkeypatch.setattr(main.history_store, "seed_from_existing_files", lambda: 0)
    _forget_process_state(monkeypatch)
    return repos


@pytest.fixture
def pack(tmp_path: Path) -> Path:
    directory = tmp_path / "my-pack"
    directory.mkdir()
    (directory / "config.json").write_text("{}")
    (directory / "transformer-distilled.safetensors").write_bytes(b"")
    return directory


def _selected(client: TestClient) -> str | None:
    return client.get("/api/v1/models").json()["selected_video_model"]


def _restart(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    _forget_process_state(monkeypatch)
    return TestClient(main.app)


def test_choice_survives_a_restart(cached: set[str], monkeypatch: pytest.MonkeyPatch) -> None:
    cached |= {Q8, Q4}
    with TestClient(main.app) as client:
        assert _selected(client) == Q8
        assert client.post("/api/v1/models/select", json={"model_id": "ltx-2.3-mlx-q4"}).is_success
        assert _selected(client) == Q4
    with _restart(monkeypatch) as client:
        assert _selected(client) == Q4


def test_local_pack_survives_a_restart_until_unregistered(
    cached: set[str], pack: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cached.add(Q8)
    with TestClient(main.app) as client:
        model_id = client.post("/api/v1/models/local", json={"path": str(pack)}).json()["id"]
        client.post("/api/v1/models/select", json={"model_id": model_id})
    with _restart(monkeypatch) as client:
        assert _selected(client) == str(pack.resolve())
        assert client.delete(f"/api/v1/models/local/{model_id}").is_success
        assert _selected(client) == Q8
    with _restart(monkeypatch) as client:
        assert _selected(client) == Q8


def test_only_downloaded_model_is_used_without_a_choice(cached: set[str]) -> None:
    cached.add(Q4)
    assert main._current_video_model() == Q4


def test_missing_choice_falls_back_then_comes_back(cached: set[str]) -> None:
    cached.add(Q4)
    main.selected_video_model = Q8  # deleted from the cache, or on an unplugged drive
    assert main._current_video_model() == Q4
    cached.add(Q8)
    assert main._current_video_model() == Q8


def test_nothing_on_disk_keeps_the_default_download(cached: set[str]) -> None:
    assert main._current_video_model() is None


@pytest.mark.parametrize("content", ["", "[]", "{}", '{"repo": 3}', "not json"])
def test_damaged_file_is_ignored(cached: set[str], content: str) -> None:
    model_selection.SELECTION_PATH.write_text(content)
    assert model_selection.load() is None
