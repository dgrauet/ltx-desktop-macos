"""Sizes shown for downloaded models: each file counts once, however many links point to it."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import main
from engine import local_models, model_download_manager
from engine.model_download_manager import ModelDownloadManager

REPO = "dgrauet/ltx-2.3-mlx-q4"
MODEL_ID = "ltx-2.3-mlx-q4"
WEIGHTS = 300_000_000


@pytest.fixture
def snapshot(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """One 0.3 GB model in an isolated HF cache, laid out as the Hub library does."""
    repo = tmp_path / "hf" / "models--dgrauet--ltx-2.3-mlx-q4"
    snapshot = repo / "snapshots" / "abc"
    snapshot.mkdir(parents=True)
    (repo / "blobs").mkdir()
    with (repo / "blobs" / "123").open("wb") as f:
        f.truncate(WEIGHTS)  # sparse: takes no space on disk
    (snapshot / "transformer-distilled-1.1.safetensors").symlink_to("../../blobs/123")
    (snapshot / "transformer-distilled.safetensors").symlink_to(
        "transformer-distilled-1.1.safetensors"
    )

    def lookup(repo_id: str, filename: str) -> str | None:
        path = snapshot / filename
        return str(path) if repo_id == REPO and path.exists() else None

    monkeypatch.setattr("huggingface_hub.try_to_load_from_cache", lookup)
    monkeypatch.setattr(model_download_manager, "_HF_CACHE", tmp_path / "hf")
    monkeypatch.setattr(local_models, "REGISTRY_PATH", tmp_path / "home" / "local_models.json")
    monkeypatch.setattr(main.history_store, "seed_from_existing_files", lambda: 0)
    (snapshot / "config.json").write_text("{}")
    return snapshot


def _sizes(manager: ModelDownloadManager) -> dict[str, float]:
    return {m["id"]: m["size_gb"] for m in manager.list_models() if m["downloaded"]}


def test_links_to_the_same_file_count_once(snapshot: Path) -> None:
    assert _sizes(ModelDownloadManager()) == {MODEL_ID: 0.3}


def test_local_pack_made_of_links_has_its_real_size(snapshot: Path) -> None:
    entry = local_models.register(snapshot)
    assert _sizes(ModelDownloadManager())[entry["id"]] == 0.3


def test_total_counts_a_pack_listed_twice_once(snapshot: Path) -> None:
    local_models.register(snapshot)
    body = TestClient(main.app).get("/api/v1/models").json()
    assert sum(m["downloaded"] for m in body["models"]) == 2
    assert body["total_disk_gb"] == 0.3


def test_total_adds_separate_packs(snapshot: Path, tmp_path: Path) -> None:
    other = tmp_path / "other"
    other.mkdir()
    (other / "config.json").write_text("{}")
    with (other / "transformer-distilled.safetensors").open("wb") as f:
        f.truncate(WEIGHTS)
    local_models.register(other)
    assert TestClient(main.app).get("/api/v1/models").json()["total_disk_gb"] == 0.6


def test_delete_reports_the_space_really_freed(snapshot: Path) -> None:
    assert ModelDownloadManager().delete_model(MODEL_ID) == pytest.approx(0.3, abs=0.001)
    assert not snapshot.exists()
