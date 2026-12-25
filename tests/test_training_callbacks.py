"""Training subprocess callbacks: real per-step loss/lr (lib metrics_callback), samples via step_callback."""

from __future__ import annotations

from pathlib import Path

import pytest
from engine import memory_manager
from engine.training import protocol
from engine.training.train_runner import make_training_callbacks


def test_metrics_callback_emits_real_step_lines(monkeypatch: pytest.MonkeyPatch) -> None:
    """The peak is the footprint of the process, not the inflated figure of MLX."""
    from ltx_trainer_mlx.trainer import StepMetrics

    monkeypatch.setattr(memory_manager, "process_peak_footprint_gb", lambda: 7.5)
    lines: list[str] = []
    _, on_metrics = make_training_callbacks(lines.append)
    on_metrics(StepMetrics(step=3, total_steps=10, loss=0.0421, lr=2e-4, step_time_s=1.5, peak_memory_gb=49.7))

    evt = protocol.parse_line(lines[0])
    assert evt == {"type": "step", "step": 3, "loss": 0.0421, "lr": 2e-4, "peak_mem_gb": 7.5}


def test_preflight_reports_the_footprint(monkeypatch: pytest.MonkeyPatch, capsys, tmp_path) -> None:
    """Not the trainer's figure, which is read before the first step."""
    from types import SimpleNamespace

    from engine.training import train_runner
    from ltx_trainer_mlx import trainer

    class FakeTrainer:
        def __init__(self, config) -> None: ...

        def train(self, **kwargs):
            return tmp_path / "lora", SimpleNamespace(peak_memory_gb=2.0)

    monkeypatch.setattr(trainer, "LtxvTrainer", FakeTrainer)
    monkeypatch.setattr(memory_manager, "process_peak_footprint_gb", lambda: 13.2)
    (tmp_path / "model").mkdir()
    monkeypatch.setattr("sys.argv", [
        "train_runner", "--data-root", str(tmp_path), "--model", str(tmp_path / "model"),
        "--text-encoder", "none", "--output", str(tmp_path), "--steps", "3", "--preflight", "3",
    ])
    assert train_runner.main() == 0
    assert "PREFLIGHT_PEAK_GB:13.20" in capsys.readouterr().err.splitlines()


def test_step_callback_only_reports_samples() -> None:
    lines: list[str] = []
    on_step, _ = make_training_callbacks(lines.append)
    on_step(5, 10, [Path("/tmp/a.mp4"), Path("/tmp/b.mp4")])
    on_step(6, 10, [])
    assert lines == ["SAMPLE:/tmp/a.mp4", "SAMPLE:/tmp/b.mp4"]


def test_callbacks_bind_to_trainer_signature() -> None:
    import inspect

    from ltx_trainer_mlx.trainer import LtxvTrainer

    on_step, on_metrics = make_training_callbacks(lambda _: None)
    inspect.signature(LtxvTrainer.train).bind(
        None, disable_progress_bars=True, step_callback=on_step, metrics_callback=on_metrics,
    )
