"""Warning shown before any run when the clips are too long to train on a 32 GB Mac."""

from __future__ import annotations

import subprocess
from pathlib import Path

import dataset_store
import main
import pytest
from engine.ffmpeg_utils import find_ffmpeg
from fastapi.testclient import TestClient

client = TestClient(main.app)


def _clip(name: str, frames: int) -> None:
    path = dataset_store.clips_dir("ds") / name
    subprocess.run(
        [find_ffmpeg(), "-y", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=25",
         "-frames:v", str(frames), "-pix_fmt", "yuv420p", str(path)],
        check=True, capture_output=True,
    )


@pytest.fixture
def warning(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """The warning for clips of these lengths on a Mac with this much memory."""
    monkeypatch.setattr(dataset_store, "TRAINING_DIR", tmp_path / "training")
    dataset_store.create_dataset("ds")

    def read(ram_gb: float, *frames: int) -> str | None:
        monkeypatch.setattr(main, "_system_ram_gb", lambda: ram_gb)
        for i, n in enumerate(frames):
            _clip(f"{i}.mp4", n)
        r = client.get("/api/v1/training/datasets/ds/memory-warning")
        assert r.status_code == 200
        return r.json()["warning"]

    return read


def test_long_clips_warn_on_32_gb(warning) -> None:
    text = warning(32.0, 17, 18, 25)
    assert text is not None
    assert "2 of 3 clips" in text and "17 frames" in text


def test_clips_of_17_frames_do_not_warn(warning) -> None:
    assert warning(32.0, 9, 17) is None


def test_more_memory_does_not_warn(warning) -> None:
    assert warning(36.0, 25) is None


def test_unknown_memory_does_not_warn(warning) -> None:
    assert warning(0.0, 25) is None


def test_empty_or_unknown_dataset_does_not_warn(warning) -> None:
    assert warning(32.0) is None
    r = client.get("/api/v1/training/datasets/ghost/memory-warning")
    assert r.json() == {"warning": None}


def test_unreadable_clip_does_not_warn(warning) -> None:
    (dataset_store.clips_dir("ds") / "notes.mp4").write_bytes(b"not a video")
    assert warning(32.0) is None


def test_dataset_id_is_checked() -> None:
    r = client.get("/api/v1/training/datasets/%2e%2e/memory-warning")
    assert r.status_code == 400
