"""Only the files a mode uses are downloaded, and a partial download is never taken for a model."""

from __future__ import annotations

from pathlib import Path

import main
import pytest
from engine import local_models, model_files
from engine.model_download_manager import ModelDownloadManager
from engine.model_files import DEV, LORA
from fastapi.testclient import TestClient
from hf_cache import put, put_video_model

Q8, Q4, Q4_25 = "dgrauet/ltx-2.3-mlx-q8", "dgrauet/ltx-2.3-mlx-q4", "dgrauet/ltx-2.5-mlx-q4"
GEMMA = "mlx-community/gemma-3-12b-it-4bit"
T2V, A2V = "/api/v1/generate/text-to-video", "/api/v1/generate/audio-to-video"
RETAKE, EXTEND = "/api/v1/generate/retake", "/api/v1/generate/extend"
AUDIO = {"prompt": "x", "source_audio_path": "/tmp/a.wav"}
VIDEO = {"prompt": "x", "source_video_path": "/tmp/v.mp4"}
SPAN = {"start_time_s": 0.0, "end_time_s": 1.0}
client = TestClient(main.app)


@pytest.fixture(autouse=True)
def submitted(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[str]:
    """Empty cache with the text encoder; returns the jobs that were accepted."""
    monkeypatch.setattr(local_models, "REGISTRY_PATH", tmp_path / "local_models.json")
    monkeypatch.setattr(main, "model_download_manager", ModelDownloadManager())
    monkeypatch.setattr(main, "selected_video_model", None)
    put(GEMMA, "config.json", *(f"model-0000{i}-of-00002.safetensors" for i in (1, 2)))
    jobs: list[str] = []

    async def submit(**kwargs) -> int:
        jobs.append(kwargs["job_type"])
        return 0

    async def refuse(*args, **kwargs) -> None:
        raise AssertionError("download or subprocess started")

    monkeypatch.setattr(main.job_queue, "submit", submit)
    monkeypatch.setattr("asyncio.create_subprocess_exec", refuse)
    monkeypatch.setattr("huggingface_hub.snapshot_download", refuse)
    return jobs


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """Stand-in for the Hub: creates the requested files, records the calls."""
    calls: list[dict] = []

    def download(
        repo_id: str, revision: str | None, allow_patterns: list[str], tqdm_class: type,
        dry_run: bool = False,
    ) -> list | None:
        if dry_run:
            return []
        calls.append({"revision": revision, "files": [p for p in allow_patterns if ".safe" in p]})
        put(repo_id, *calls[-1]["files"], sha=revision or "head")

    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    return calls


def _missing(response) -> dict[str, float]:
    assert response.status_code == 428, response.text
    return {m["id"]: m["size_gb"] for m in response.json()["detail"]["models"]}


def _download(model_id: str) -> None:
    main.model_download_manager.start_download("d", model_id)
    main.model_download_manager.download_model("d", model_id)


MODES = [
    (T2V, {"prompt": "x"}, set()),
    (T2V, {"prompt": "x", "pipeline_type": "one-stage"}, {DEV}),
    (T2V, {"prompt": "x", "pipeline_type": "two-stage"}, {DEV, LORA}),
    (T2V, {"prompt": "x", "pipeline_type": "two-stage", "low_ram": True}, {DEV}),
    (T2V, {"prompt": "x", "pipeline_type": "two-stage-hq"}, {DEV, LORA}),
    (A2V, AUDIO, {DEV, LORA}),
    (A2V, {**AUDIO, "low_ram": True}, {DEV}),
    (RETAKE, {**VIDEO, **SPAN}, {DEV}),
    (EXTEND, VIDEO, {DEV}),
    ("/api/v1/generate/ic-lora", {"prompt": "x", "source_control_path": "/tmp/c.mp4"}, set()),
]


@pytest.mark.parametrize(("route", "body", "parts"), MODES)
def test_each_mode_asks_for_its_own_files(
    route: str, body: dict, parts: set[str], submitted: list[str]
) -> None:
    put_video_model(Q4)
    if parts:
        expected = {f"ltx-2.3-mlx-q4:{part}" for part in parts}
        assert set(_missing(client.post(route, json=body))) == expected
        assert submitted == []
        put_video_model(Q4, *parts)
    response = client.post(route, json=body)
    if "ic-lora" not in route:  # it needs its LoRA next
        assert response.is_success, response.text
        assert len(submitted) == 1


def test_a_new_mac_downloads_a_third_of_the_repo() -> None:
    assert _missing(client.post(T2V, json={"prompt": "x"})) == {"ltx-2.3-mlx-q8": 29.76}
    body = {"prompt": "x", "pipeline_type": "one-stage"}
    assert _missing(client.post(T2V, json=body)) == {
        "ltx-2.3-mlx-q8": 29.76, "ltx-2.3-mlx-q8:dev": 20.6,
    }


def test_settings_are_only_suggested_for_what_they_list() -> None:
    put_video_model(Q4)
    body = {"prompt": "x", "pipeline_type": "one-stage"}
    message = client.post(T2V, json=body).json()["detail"]["message"]
    assert "dev weights (11.3 GB)" in message and "Settings" not in message


def test_catalog_sizes() -> None:
    models = ModelDownloadManager().list_models()
    sizes = {m["id"]: m["size_gb"] for m in models if m["model_type"] == "video_generator"}
    assert sizes == {
        "ltx-2.3-mlx-q8": 29.76, "ltx-2.3-mlx-q4": 20.48, "ltx-2.3-mlx": 47.15,
        "ltx-2.5-mlx-q8": 45.19, "ltx-2.5-mlx-q4": 30.46,
    }


def test_interrupted_download_is_not_a_model_and_resumes(hub: list[dict]) -> None:
    snapshot = put_video_model(Q4)
    for name in ("connector.safetensors", "vocoder.safetensors"):
        (snapshot / name).unlink()
    (snapshot / "connector.safetensors").symlink_to("../../blobs/not-there")
    assert main._current_video_model() is None
    entry = main.model_download_manager.get_model("ltx-2.3-mlx-q4")
    assert not entry["downloaded"] and entry["size_gb"] == 6.6  # what is left
    (snapshot / "connector.safetensors").unlink()
    _download("ltx-2.3-mlx-q4")
    assert hub == [
        {"revision": "abc", "files": ["connector.safetensors", "vocoder.safetensors"]},
    ]
    # Complete even when the library reported no progress
    assert main.model_download_manager.get_download_status("d")["progress"] == 1.0
    assert main._current_video_model() == Q4


def test_extra_files_join_the_model_they_complete(hub: list[dict]) -> None:
    """A newer revision, even of the model card alone, has its own folder without the base files."""
    put_video_model(Q4)
    _download("ltx-2.3-mlx-q4:dev")
    assert hub == [{"revision": "abc", "files": ["transformer-dev.safetensors"]}]
    assert main._current_video_model() == Q4
    assert client.post(T2V, json={"prompt": "x", "pipeline_type": "one-stage"}).is_success


def test_first_download_takes_the_latest_revision_without_the_extras(hub: list[dict]) -> None:
    _download("ltx-2.3-mlx-q4")
    assert hub[0]["revision"] is None
    assert not any("dev" in f or "lora" in f for f in hub[0]["files"])
    assert len([f for f in hub[0]["files"] if f.startswith("transformer")]) == 1


def test_files_that_do_not_come_are_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    put_video_model(Q4)
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda **kwargs: None)
    with pytest.raises(RuntimeError, match="missing"):
        _download("ltx-2.3-mlx-q4:dev")
    assert main.model_download_manager.get_download_status("d")["status"] == "failed"


def test_older_full_downloads_still_work() -> None:
    """Repos downloaded before the 1.1 files existed."""
    snapshot = put_video_model(Q4, DEV, LORA)
    for name in ("transformer-distilled", "ltx-2.3-22b-distilled-lora-384"):
        (snapshot / f"{name}-1.1.safetensors").rename(snapshot / f"{name}.safetensors")
    for mode in ("distilled", "two-stage"):
        assert client.post(T2V, json={"prompt": "x", "pipeline_type": mode}).is_success


def test_base_model_stays_usable_while_an_extra_downloads() -> None:
    put_video_model(Q4)
    main.model_download_manager.start_download("d", "ltx-2.3-mlx-q4:dev")
    assert client.post(T2V, json={"prompt": "x"}).is_success
    detail = client.post(T2V, json={"prompt": "x", "pipeline_type": "one-stage"}).json()["detail"]
    assert detail["message"].startswith("Still downloading LTX-2.3 (int4) dev weights")


def test_ltx25_extras() -> None:
    put_video_model(Q4_25)
    body = {"prompt": "x", "pipeline_type": "two-stage", "low_ram": True}
    assert _missing(client.post(T2V, json=body)) == {"ltx-2.5-mlx-q4:dev": 11.32}


def test_pack_registered_from_the_cache_is_completed_like_the_model() -> None:
    snapshot = put_video_model(Q4)
    main.selected_video_model = local_models.register(snapshot)["path"]
    body = {"prompt": "x", "pipeline_type": "one-stage"}
    assert _missing(client.post(T2V, json=body)) == {"ltx-2.3-mlx-q4:dev": 11.32}


def test_other_local_pack_says_what_is_missing(tmp_path: Path) -> None:
    pack = tmp_path / "pack"
    pack.mkdir()
    (pack / "config.json").write_text("{}")
    (pack / "transformer-distilled.safetensors").touch()
    main.selected_video_model = local_models.register(pack)["path"]
    assert client.post(T2V, json={"prompt": "x"}).is_success
    answer = client.post(T2V, json={"prompt": "x", "pipeline_type": "one-stage"})
    assert answer.status_code == 400 and "transformer-dev.safetensors" in answer.json()["detail"]
    (pack / "transformer-dev.safetensors").touch()
    assert client.post(T2V, json={"prompt": "x", "pipeline_type": "one-stage"}).is_success


def test_extras_are_not_models_of_their_own() -> None:
    put_video_model(Q4, DEV)
    assert not any(":" in m["id"] for m in client.get("/api/v1/models").json()["models"])
    selection = client.post("/api/v1/models/select", json={"model_id": "ltx-2.3-mlx-q4:dev"})
    assert selection.status_code == 400
    assert client.delete("/api/v1/models/ltx-2.3-mlx-q4:dev").status_code == 400
    assert (model_files.cached_snapshot(Q4) / "transformer-dev.safetensors").exists()
