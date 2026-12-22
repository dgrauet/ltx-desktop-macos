"""macOS GPU watchdog: the driver setting reaches every subprocess, its error is named correctly."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from engine.mlx_runner import _failure_message

BACKEND = Path(__file__).parent.parent / "backend"
VAR = "AGX_RELAX_CDM_CTXSTORE_TIMEOUT"

# Records the variable at the moment MLX is first imported: later would be too late for Metal.
_PROBE = """
import importlib, os, sys
class Spy:
    def find_spec(self, name, path=None, target=None):
        if name == "mlx.core" and not seen:
            seen.append(os.environ.get("AGX_RELAX_CDM_CTXSTORE_TIMEOUT"))
seen = []
sys.meta_path.insert(0, Spy())
importlib.import_module(sys.argv[1])
import mlx.core
child = __import__("subprocess").run(["/usr/bin/env"], capture_output=True, text=True).stdout
inherited = [l.split("=")[1] for l in child.splitlines() if l.startswith("AGX_RELAX")]
print(seen[0], inherited[0])
"""


def _probe(module: str, value: str | None) -> list[str]:
    env = {k: v for k, v in os.environ.items() if k != VAR}
    if value is not None:
        env[VAR] = value
    out = subprocess.run(
        [sys.executable, "-c", _PROBE, module], cwd=BACKEND, env=env,
        capture_output=True, text=True, check=True, timeout=120,
    )
    return out.stdout.split()


@pytest.mark.parametrize(
    "module",
    [
        "main",
        "engine.generate_v23",
        "engine.training.train_runner",
        "engine.training.preprocess_runner",
    ],
)
def test_set_before_mlx_and_inherited(module: str) -> None:
    assert _probe(module, None) == ["1", "1"]


def test_explicit_value_wins() -> None:
    assert _probe("engine.generate_v23", "0") == ["0", "0"]


@pytest.mark.parametrize("returncode", [1, -6])
def test_watchdog_kill_is_not_reported_as_out_of_memory(returncode: int) -> None:
    tail = "[METAL] Impacting Interactivity (0000000e:kIOGPUCommandBufferCallbackError)"
    message = _failure_message(returncode, tail)
    assert "display responsive" in message and "out of memory" not in message
    assert tail in message


def test_other_failures_keep_their_message() -> None:
    assert _failure_message(-6, "x").startswith("GPU out of memory")
    assert _failure_message(1, "x") == "Generation subprocess failed (exit 1). x"
