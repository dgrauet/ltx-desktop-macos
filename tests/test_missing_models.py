"""Nothing is downloaded without the user's agreement: requests that miss a model are refused."""

from __future__ import annotations

import asyncio
from pathlib import Path

import dataset_store
import main
import pytest
import training_store
from engine import local_models, mlx_runner
from engine.model_download_manager import ModelDownloadManager
from fastapi.testclient import TestClient
from hf_cache import put, put_video_model

VIDEO_Q8 = "dgrauet/ltx-2.3-mlx-q8"
VIDEO_Q4 = "dgrauet/ltx-2.3-mlx-q4"
VIDEO_25 = "dgrauet/ltx-2.5-mlx-q4"
GEMMA = "mlx-community/gemma-3-12b-it-4bit"
SHARDS = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")

T2V = "/api/v1/generate/text-to-video"
VIDEO_ROUTES = [
    (T2V, {"prompt": "x"}),
    ("/api/v1/generate/image-to-video", {"prompt": "x", "source_image_path": "/tmp/i.png"}),
    ("/api/v1/generate/audio-to-video", {"prompt": "x", "source_audio_path": "/tmp/a.wav"}),
    ("/api/v1/generate/ic-lora", {"prompt": "x", "source_control_path": "/tmp/c.mp4"}),
    ("/api/v1/generate/retake",
     {"prompt": "x", "source_video_path": "/tmp/v.mp4", "start_time_s": 0.0, "end_time_s": 1.0}),
    ("/api/v1/generate/extend", {"prompt": "x", "source_video_path": "/tmp/v.mp4"}),
    ("/api/v1/training/preflight", {"dataset_id": "ds"}),
    ("/api/v1/training/runs", {"dataset_id": "ds", "steps": 10}),
]
# Files these routes need besides the base model: the dev transformer, then the distilled LoRA
EXTRAS = {
    "/api/v1/generate/audio-to-video": 2,
    "/api/v1/generate/retake": 1,
    "/api/v1/generate/extend": 1,
}
EXTRA_GB = {route: 20.6 + (7.61 if n == 2 else 0) for route, n in EXTRAS.items()}
EXTRA_GB["/api/v1/generate/ic-lora"] = 0.65  # its default LoRA
client = TestClient(main.app)


@pytest.fixture(autouse=True)
def cached(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> set[tuple[str, str]]:
    """Empty HF cache; add ``(repo, file)`` to the returned set to put a file in it."""

    class Files(set):
        def add(self, item: tuple[str, str]) -> None:
            repo, name = item
            put_video_model(repo) if name == "*" else put(repo, name)

        def __ior__(self, items):
            for item in items:
                self.add(item)
            return self

    files = Files()
    monkeypatch.setattr(local_models, "REGISTRY_PATH", tmp_path / "local_models.json")
    monkeypatch.setattr(main, "model_download_manager", ModelDownloadManager())
    monkeypatch.setattr(main, "selected_video_model", None)
    monkeypatch.setattr(main, "free_disk_gb", lambda: 250.0)

    # If a guard is missing, the request goes on: it must neither start a real run (which would
    # download the model) nor write to the developer's ~/.ltx-desktop.
    async def spawn(*args, **kwargs):
        raise AssertionError("subprocess started")

    async def supervise(*args, **kwargs) -> None:
        return None

    monkeypatch.setattr("asyncio.create_subprocess_exec", spawn)
    monkeypatch.setattr(main, "_training_supervisor", supervise)
    monkeypatch.setattr(training_store, "TRAINING_DIR", tmp_path / "training")
    monkeypatch.setattr(training_store, "RUNS_DIR", tmp_path / "training" / "runs")
    monkeypatch.setattr(dataset_store, "TRAINING_DIR", tmp_path / "training")
    return files


@pytest.fixture
def submitted(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    jobs: list[str] = []

    async def submit(**kwargs) -> int:
        jobs.append(kwargs["job_type"])
        return 0

    monkeypatch.setattr(main.job_queue, "submit", submit)
    return jobs


def _video(repo: str) -> tuple[str, str]:
    return repo, "*"


def _missing(response) -> dict[str, bool]:
    assert response.status_code == 428, response.text
    detail = response.json()["detail"]
    assert detail["code"] == "models_missing"
    return {m["id"]: m["downloading"] for m in detail["models"]}


@pytest.mark.parametrize(("route", "body"), VIDEO_ROUTES)
def test_nothing_on_disk_refuses_every_route(route: str, body: dict, submitted: list[str]) -> None:
    r = client.post(route, json=body)
    extra_ids = ("ltx-2.3-mlx-q8:dev", "ltx-2.3-mlx-q8:lora")[:EXTRAS.get(route, 0)]
    extras = {i: False for i in extra_ids}
    if "ic-lora" in route:
        extras["ltx-2.3-ic-lora-union-control"] = False
    assert _missing(r) == {"ltx-2.3-mlx-q8": False, "gemma-3-12b-it-4bit": False, **extras}
    detail = r.json()["detail"]
    assert detail["free_gb"] == 250.0
    assert f"{29.76 + 8.1 + EXTRA_GB.get(route, 0):.1f} GB" in detail["message"]
    assert submitted == []


def test_only_the_missing_part_is_listed(cached: set, submitted: list[str]) -> None:
    cached.add(_video(VIDEO_Q4))
    assert _missing(client.post(T2V, json={"prompt": "x"})) == {"gemma-3-12b-it-4bit": False}
    cached.add((GEMMA, SHARDS[0]))  # an interrupted download: one shard out of two
    assert _missing(client.post(T2V, json={"prompt": "x"})) == {"gemma-3-12b-it-4bit": False}
    cached.add((GEMMA, SHARDS[1]))
    assert client.post(T2V, json={"prompt": "x"}).is_success
    assert submitted == ["t2v"]


def test_the_text_encoder_is_not_used_before_its_download_ends(cached: set) -> None:
    cached |= {_video(VIDEO_Q4), *((GEMMA, s) for s in SHARDS)}  # weights there, tokenizer not yet
    main.model_download_manager.start_download("d1", "gemma-3-12b-it-4bit")
    assert _missing(client.post(T2V, json={"prompt": "x"})) == {"gemma-3-12b-it-4bit": True}


def test_ltx25_embeds_its_text_encoder(
    cached: set, submitted: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    cached.add(_video(VIDEO_25))
    monkeypatch.setattr(main, "detect_family", lambda path: main.FAMILY_25)
    assert client.post(T2V, json={"prompt": "x"}).is_success
    assert submitted == ["t2v"]


def test_enhance_needs_the_text_encoder_only(
    cached: set, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def enhance(**kwargs) -> str:
        return "better"

    monkeypatch.setattr(main, "run_prompt_enhance", enhance)
    r = client.post("/api/v1/prompt/enhance", json={"prompt": "a cat"})
    assert _missing(r) == {"gemma-3-12b-it-4bit": False}
    cached |= {(GEMMA, s) for s in SHARDS}
    r = client.post("/api/v1/prompt/enhance", json={"prompt": "a cat"})
    assert r.json()["enhanced"] == "better"


def test_a_model_being_downloaded_is_not_used_nor_offered_again(
    cached: set, submitted: list[str]
) -> None:
    """The transformer lands before the other files: the model is not usable yet."""
    cached |= {_video(VIDEO_Q4), *((GEMMA, s) for s in SHARDS)}
    main.model_download_manager.start_download("d1", "ltx-2.3-mlx-q4")
    r = client.post(T2V, json={"prompt": "x"})
    assert _missing(r) == {"ltx-2.3-mlx-q4": True}
    assert r.json()["detail"]["message"].startswith("Still downloading LTX-2.3 (int4)")
    main.model_download_manager._downloads["d1"]["status"] = "completed"
    assert client.post(T2V, json={"prompt": "x"}).is_success
    assert submitted == ["t2v"]


def test_another_model_stays_usable_during_a_download(cached: set, submitted: list[str]) -> None:
    cached |= {_video(VIDEO_Q4), _video(VIDEO_Q8), *((GEMMA, s) for s in SHARDS)}
    main.model_download_manager.start_download("d1", "ltx-2.3-mlx-q8")
    assert main._current_video_model() == VIDEO_Q4
    assert client.post(T2V, json={"prompt": "x"}).is_success


def test_a_queued_job_never_falls_back_to_a_download(monkeypatch: pytest.MonkeyPatch) -> None:
    async def spawn(*args, **kwargs):
        raise AssertionError("subprocess started")

    monkeypatch.setattr(mlx_runner.asyncio, "create_subprocess_exec", spawn)
    with pytest.raises(RuntimeError, match="is not on this Mac"):
        asyncio.run(mlx_runner.run_mlx_generation(
            "x", 256, 256, 9, 1, 24, output_path="/tmp/o.mp4", venv_python="py",
        ))
