"""Training memory check: verdicts from a fake training subprocess.

The interpreter the backend starts is replaced by a small shell script, so no test can ever start
a real training run, even if a guard is removed.
"""

from __future__ import annotations

import asyncio
import subprocess
import sys
from pathlib import Path

import dataset_store
import main
import pytest
import training_store
from engine.memory_manager import process_peak_footprint_gb
from fastapi.testclient import TestClient
from training_lock import training_lock

client = TestClient(main.app)
URL = "/api/v1/training/preflight"
BACKEND = Path(main.__file__).parent


@pytest.fixture
def fake_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Give the shell code that stands for each runner. The Mac has 20 GB available."""
    monkeypatch.setattr(dataset_store, "TRAINING_DIR", tmp_path / "training")
    monkeypatch.setattr(main, "_require_models", lambda *a, **k: None)
    monkeypatch.setattr(main, "_require_capability", lambda *a, **k: None)
    monkeypatch.setattr(main, "get_memory_stats", lambda: {"system_available_gb": 20.0})
    dataset_store.create_dataset("ds")

    def install(train: str, preprocess: str = "exit 0") -> None:
        script = tmp_path / "python"
        script.write_text(
            f'#!/bin/sh\ncase "$2" in\n*preprocess_runner) {preprocess} ;;\n*) {train} ;;\nesac\n'
        )
        script.chmod(0o755)
        monkeypatch.setattr(main, "get_python_binary", lambda: str(script))

    yield install
    assert not training_lock.is_held(), "the check must release the training lock"


def test_small_peak_is_ok(fake_run) -> None:
    fake_run("echo PREFLIGHT_PEAK_GB:11.9 >&2")
    r = client.post(URL, json={"dataset_id": "ds"})
    assert r.json() == {"verdict": "ok", "peak_gb": 11.9}


@pytest.mark.parametrize("peak", [12.0, 19.0, 25.0])
def test_large_peak_is_risky(fake_run, peak: float) -> None:
    """Even above the available memory: the steps did complete, so this is not an "oom"."""
    fake_run(f"echo PREFLIGHT_PEAK_GB:{peak} >&2")
    r = client.post(URL, json={"dataset_id": "ds"})
    assert r.json() == {"verdict": "risky", "peak_gb": peak}


@pytest.mark.parametrize("death", ["kill -9 $$", "exit 137"])
@pytest.mark.parametrize("before", ["", "echo PREFLIGHT_PEAK_GB:5.0 >&2; "])
def test_killed_run_is_oom(fake_run, death: str, before: str) -> None:
    fake_run(before + death)
    r = client.post(URL, json={"dataset_id": "ds"})
    assert r.status_code == 200
    assert r.json() == {"verdict": "oom", "peak_gb": None}


def test_killed_preprocessing_is_oom(fake_run) -> None:
    fake_run("echo PREFLIGHT_PEAK_GB:5.0 >&2", preprocess="kill -9 $$")
    r = client.post(URL, json={"dataset_id": "ds"})
    assert r.json() == {"verdict": "oom", "peak_gb": None}


def test_failed_run_reports_its_last_lines(fake_run) -> None:
    fake_run("echo PREFLIGHT_PEAK_GB:5.0 >&2; echo 'ERROR:ValueError: bad latents' >&2; exit 1")
    r = client.post(URL, json={"dataset_id": "ds"})
    assert r.status_code == 500
    assert "ValueError: bad latents" in r.json()["detail"]


def test_silent_failure_reports_the_exit_code(fake_run) -> None:
    fake_run("exit 3")
    r = client.post(URL, json={"dataset_id": "ds"})
    assert r.status_code == 500
    assert "exit code 3" in r.json()["detail"]


@pytest.mark.parametrize("line", ["", "PREFLIGHT_PEAK_GB:0.00", "PREFLIGHT_PEAK_GB:oops"])
def test_missing_peak_is_an_error_not_ok(fake_run, line: str) -> None:
    fake_run(f"echo STATUS:Training >&2; echo {line} >&2")
    r = client.post(URL, json={"dataset_id": "ds"})
    assert r.status_code == 500
    assert "no memory figure" in r.json()["detail"]


def test_available_memory_is_read_before_the_run(fake_run, monkeypatch, tmp_path) -> None:
    """Afterwards, the memory the run used is free again or was taken from other apps."""
    ran = tmp_path / "ran"
    fake_run(f"touch {ran}; echo PREFLIGHT_PEAK_GB:5.0 >&2")
    monkeypatch.setattr(
        main, "get_memory_stats", lambda: {"system_available_gb": 1.0 if ran.exists() else 20.0}
    )
    assert client.post(URL, json={"dataset_id": "ds"}).json()["verdict"] == "ok"
    assert ran.exists()


def test_run_records_its_footprint_under_a_new_key(fake_run, monkeypatch, tmp_path) -> None:
    """Older runs stored an inflated figure as "peak_mem_gb": the app no longer shows it."""
    monkeypatch.setattr(training_store, "RUNS_DIR", tmp_path / "runs")
    training_store.create_run("r", dataset_id="ds", config_path="", created_at="")
    fake_run("echo STEP:1:0.5:0.0001:7.5 >&2; echo STEP:2:0.5:0.0001:7.0 >&2")
    asyncio.run(main._training_supervisor("r", "job", "ds", low_ram=True, rank=4, steps=2))
    run = training_store.get_run("r")
    assert run["status"] == "completed"
    assert run["peak_footprint_gb"] == 7.5
    assert "peak_mem_gb" not in run


def test_process_peak_footprint_is_a_high_water_mark() -> None:
    """Counts memory that was freed since. A subprocess, so that the numbers are its own."""
    code = (
        "import mmap\n"
        "from engine.memory_manager import process_peak_footprint_gb as peak\n"
        "before = peak()\n"
        # Unmapped at once, unlike freed objects, which can stay in the footprint
        "data = mmap.mmap(-1, 300 * 1024**2, flags=mmap.MAP_PRIVATE | mmap.MAP_ANON)\n"
        "for _ in range(300): data.write(b'x' * 1024**2)\n"
        "data.close()\n"
        "print(before, peak())"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=BACKEND
    ).stdout.split()
    before, after = map(float, out)
    assert 0 < before < 0.3
    assert 0.28 < after - before < 0.5
    assert process_peak_footprint_gb() > 0
