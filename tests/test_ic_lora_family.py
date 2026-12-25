"""An IC-LoRA only runs with the model family it was made for, and is never downloaded unasked."""

from __future__ import annotations

import asyncio
import json
import struct
from pathlib import Path

import main
import pytest
from engine import local_models
from engine.model_download_manager import _KNOWN_MODELS, ModelDownloadManager
from engine.model_family import FAMILY_23, FAMILY_25, lora_family
from fastapi.testclient import TestClient
from hf_cache import put, put_video_model

VIDEO = {FAMILY_23: "dgrauet/ltx-2.3-mlx-q4", FAMILY_25: "dgrauet/ltx-2.5-mlx-q4"}
GEMMA = "mlx-community/gemma-3-12b-it-4bit"
IC_LORAS = {m["id"]: m for m in _KNOWN_MODELS if m["model_type"] == "ic-lora"}
COLOR = {f: f"ltx-{f}-ic-lora-colorization" for f in VIDEO}
UNION = "ltx-2.3-ic-lora-union-control"
OTHER = {FAMILY_23: FAMILY_25, FAMILY_25: FAMILY_23}
ROUTE = "/api/v1/generate/ic-lora"
client = TestClient(main.app)


@pytest.fixture(autouse=True)
def submitted(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[main.ICLoraRequest]:
    """Cache with the 2.3 text encoder only; returns the requests that were queued."""
    monkeypatch.setattr(local_models, "REGISTRY_PATH", tmp_path / "local_models.json")
    monkeypatch.setattr(main, "model_download_manager", ModelDownloadManager())
    monkeypatch.setattr(main, "selected_video_model", None)
    monkeypatch.setattr(main, "_system_ram_gb", lambda: 128.0)
    put(GEMMA, *(f"model-0000{i}-of-00002.safetensors" for i in (1, 2)))
    requests: list[main.ICLoraRequest] = []

    async def submit(**kwargs) -> int:
        requests.append(kwargs["coroutine_factory"].__defaults__[1])
        return 0

    async def refuse(*args, **kwargs) -> None:
        raise AssertionError("download or subprocess started")

    monkeypatch.setattr(main.job_queue, "submit", submit)
    monkeypatch.setattr("asyncio.create_subprocess_exec", refuse)
    monkeypatch.setattr("huggingface_hub.snapshot_download", refuse)
    return requests


def _use(monkeypatch: pytest.MonkeyPatch, family: str) -> None:
    """Put a complete video model of this family on disk and select it."""
    snapshot = put_video_model(VIDEO[family])
    config = {"transformer": {"ff_bias": False} if family == FAMILY_25 else {}}
    (snapshot / "embedded_config.json").write_text(json.dumps(config))
    monkeypatch.setattr(main, "selected_video_model", VIDEO[family])


def _put_lora(lora_id: str) -> str:
    entry = IC_LORAS[lora_id]
    return str(put(entry["hf_repo"], *entry["hf_allow_patterns"]) / entry["hf_allow_patterns"][0])


def _post(**body):
    return client.post(ROUTE, json={"prompt": "x", "source_control_path": "/tmp/c.mp4", **body})


def _write_lora(path: Path, metadata: dict[str, str]) -> Path:
    header = json.dumps({"__metadata__": metadata}).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header)
    return path


# --- Catalog ---


def test_every_ic_lora_of_the_catalog_names_its_family() -> None:
    """The ID, the repo and the file all carry the version, so none can be filed under the other."""
    assert {m["family"] for m in IC_LORAS.values()} == {FAMILY_23, FAMILY_25}
    for lora_id, entry in IC_LORAS.items():
        family, (name,) = entry["family"], entry["hf_allow_patterns"]
        assert lora_id.startswith(f"ltx-{family}-ic-lora-")
        assert entry["hf_repo"].startswith(f"Lightricks/LTX-{family}-22b-IC-LoRA-")
        assert lora_family(name) == family


def test_the_app_is_told_the_family_but_no_capabilities() -> None:
    listed = {m["id"]: m for m in client.get("/api/v1/models").json()["models"]}
    for family, lora_id in COLOR.items():
        assert listed[lora_id]["family"] == family
        assert listed[lora_id]["capabilities"] is None


# --- Right and wrong pairs ---


@pytest.mark.parametrize("family", VIDEO)
def test_right_pair_is_queued(
    monkeypatch: pytest.MonkeyPatch, submitted: list[main.ICLoraRequest], family: str
) -> None:
    _use(monkeypatch, family)
    _put_lora(COLOR[family])
    r = _post(ic_lora_id=COLOR[family])
    assert r.is_success, r.text
    assert [req.ic_lora_id for req in submitted] == [COLOR[family]]


@pytest.mark.parametrize("on_disk", [True, False])
@pytest.mark.parametrize("family", VIDEO)
def test_wrong_pair_is_refused_before_offering_a_download(
    monkeypatch: pytest.MonkeyPatch, submitted: list, family: str, on_disk: bool
) -> None:
    _use(monkeypatch, family)
    wrong = COLOR[OTHER[family]]
    if on_disk:
        _put_lora(wrong)
    r = _post(ic_lora_id=wrong)
    assert r.status_code == 400, r.text
    detail = r.json()["detail"]
    assert f"was made for LTX-{OTHER[family]}" in detail
    assert f"the selected model is LTX-{family}" in detail
    assert submitted == []


@pytest.mark.parametrize("family", VIDEO)
def test_wrong_pair_is_refused_by_path_too(
    monkeypatch: pytest.MonkeyPatch, submitted: list, tmp_path: Path, family: str
) -> None:
    _use(monkeypatch, family)
    assert _post(ic_lora_path=_put_lora(COLOR[OTHER[family]])).status_code == 400
    wrong = _write_lora(tmp_path / "mine.safetensors", {"model_version": OTHER[family] + ".0"})
    assert _post(ic_lora_path=str(wrong)).status_code == 400
    assert submitted == []
    right = _write_lora(tmp_path / "ok.safetensors", {"model_version": family})
    assert _post(ic_lora_path=str(right)).is_success
    unknown = _write_lora(tmp_path / "unknown.safetensors", {})
    assert _post(ic_lora_path=str(unknown)).is_success


def test_a_path_that_does_not_exist_is_never_taken_for_a_repo(
    monkeypatch: pytest.MonkeyPatch, submitted: list
) -> None:
    _use(monkeypatch, FAMILY_25)
    r = _post(ic_lora_path="Lightricks/LTX-2.5-22b-IC-LoRA-Deblur")
    assert r.status_code == 400 and "not found" in r.json()["detail"]
    assert submitted == []


def test_unknown_or_unsuitable_id_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    _use(monkeypatch, FAMILY_25)
    for model_id in ("nope", "ltx-2.5-dfr-detailing-lora", "ltx-2.5-mlx-q4"):
        r = _post(ic_lora_id=model_id)
        assert r.status_code == 400 and model_id in r.json()["detail"]


def test_the_default_ic_lora_is_for_23_only(
    monkeypatch: pytest.MonkeyPatch, submitted: list[main.ICLoraRequest]
) -> None:
    _use(monkeypatch, FAMILY_23)
    _put_lora(UNION)
    assert _post().is_success and len(submitted) == 1
    _use(monkeypatch, FAMILY_25)
    r = _post()
    assert r.status_code == 400 and "Choose an IC-LoRA made for LTX-2.5" in r.json()["detail"]


# --- Missing IC-LoRA ---


@pytest.mark.parametrize(
    ("family", "lora_id", "size"),
    [
        (FAMILY_23, None, 0.65),
        (FAMILY_23, COLOR[FAMILY_23], 0.91),
        (FAMILY_25, "ltx-2.5-ic-lora-layout-to-render", 1.31),
    ],
)
def test_missing_ic_lora_is_offered_with_its_size(
    monkeypatch: pytest.MonkeyPatch, submitted: list, family: str, lora_id: str | None, size: float
) -> None:
    _use(monkeypatch, family)
    r = _post(ic_lora_id=lora_id)
    assert r.status_code == 428, r.text
    detail = r.json()["detail"]
    assert [(m["id"], m["size_gb"]) for m in detail["models"]] == [(lora_id or UNION, size)]
    assert f"({size:.1f} GB)" in detail["message"]
    assert submitted == []


def test_an_ic_lora_being_downloaded_is_not_offered_again(monkeypatch: pytest.MonkeyPatch) -> None:
    _use(monkeypatch, FAMILY_25)
    main.model_download_manager.start_download("d1", COLOR[FAMILY_25])
    r = _post(ic_lora_id=COLOR[FAMILY_25])
    assert r.status_code == 428
    assert [m["downloading"] for m in r.json()["detail"]["models"]] == [True]


# --- Run ---


@pytest.mark.parametrize(
    ("family", "ram", "low_ram"),
    [(FAMILY_25, 32.0, True), (FAMILY_25, 64.0, False), (FAMILY_23, 32.0, False)],
)
def test_25_streams_its_weights_on_small_macs(
    monkeypatch: pytest.MonkeyPatch,
    submitted: list[main.ICLoraRequest],
    family: str,
    ram: float,
    low_ram: bool,
) -> None:
    _use(monkeypatch, family)
    _put_lora(COLOR[family])
    monkeypatch.setattr(main, "_system_ram_gb", lambda: ram)
    assert _post(ic_lora_id=COLOR[family]).is_success
    assert submitted[0].low_ram is low_ram


@pytest.fixture
def ran(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Stub the pipeline; returns the IC-LoRA files it was started with."""
    paths: list[str] = []

    async def generate(**kwargs):
        paths.append(kwargs["ic_lora_path"])
        raise RuntimeError("stop here")

    monkeypatch.setattr(main.iclora_pipeline, "generate", generate)
    monkeypatch.setattr(main, "jobs", {"j": {}})
    return paths


def _run(**body) -> str:
    req = main.ICLoraRequest(prompt="x", source_control_path="/tmp/c.mp4", **body)
    asyncio.run(main._run_ic_lora("j", req))
    assert main.jobs["j"]["status"] == "failed"
    return main.jobs["j"]["error"]


def test_a_queued_job_runs_the_file_of_its_own_family(
    monkeypatch: pytest.MonkeyPatch, ran: list[str]
) -> None:
    _use(monkeypatch, FAMILY_25)
    files = {f: _put_lora(lora_id) for f, lora_id in COLOR.items()}
    assert _run(ic_lora_id=COLOR[FAMILY_25]) == "stop here"
    assert ran == [files[FAMILY_25]]


def test_a_queued_job_is_stopped_when_the_model_changed_meanwhile(
    monkeypatch: pytest.MonkeyPatch, ran: list[str]
) -> None:
    _use(monkeypatch, FAMILY_23)
    _put_lora(COLOR[FAMILY_25])
    assert "was made for LTX-2.5" in _run(ic_lora_id=COLOR[FAMILY_25])
    assert ran == []


def test_a_queued_job_is_stopped_when_its_ic_lora_was_deleted(
    monkeypatch: pytest.MonkeyPatch, ran: list[str]
) -> None:
    _use(monkeypatch, FAMILY_25)
    assert "not on this Mac anymore" in _run(ic_lora_id=COLOR[FAMILY_25])
    assert ran == []


# --- Family of a file ---


@pytest.mark.parametrize(
    ("name", "metadata", "family"),
    [
        ("ltx-2.5-22b-ic-lora-restore-1.0.safetensors", {"model_version": "2.3"}, "2.5"),
        ("LTX_2.3_Clay.safetensors", {}, "2.3"),
        ("mine-1.0.safetensors", {"model_version": "2.3.0"}, "2.3"),
        ("mine.safetensors", {"model_version": "dev"}, None),
        ("mine.safetensors", {}, None),
    ],
)
def test_lora_family(tmp_path: Path, name: str, metadata: dict, family: str | None) -> None:
    assert lora_family(_write_lora(tmp_path / name, metadata)) == family


@pytest.mark.parametrize("content", [b"", b"abc", b"\xff" * 64, struct.pack("<Q", 2) + b"[]"])
def test_lora_family_of_a_damaged_file_is_unknown(tmp_path: Path, content: bytes) -> None:
    path = tmp_path / "x.safetensors"
    path.write_bytes(content)
    assert lora_family(path) is None
