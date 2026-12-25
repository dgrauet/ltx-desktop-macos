"""LoRAs are not fused into the model on Macs where fusing would not fit in memory."""

from __future__ import annotations

import asyncio
from pathlib import Path

import mlx.core as mx
import pytest
from engine import mlx_runner
from ltx_core_mlx.loader.lora_adapters import lora_mode_from_env, resolve_lora_mode

LORA = {"lora_args": ["/tmp/style.safetensors:0.7"]}
IC_LORA = {"mode": "ic-lora", "ic_lora_path": "/tmp/control.safetensors"}
ENV = "LTX2_LORA_MODE"


@pytest.fixture
def child_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Environment of the generation subprocess on a Mac with this much memory."""
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.setenv("LTX_PREVIEW", "0")

    def read(ram_gb: float, **options) -> dict[str, str]:
        seen: dict[str, str] = {}

        async def spawn(*cmd, env: dict[str, str], **kwargs):
            seen.update(env)
            raise InterruptedError  # nothing is started

        monkeypatch.setattr(mlx_runner, "system_ram_gb", lambda: ram_gb)
        monkeypatch.setattr(mlx_runner.asyncio, "create_subprocess_exec", spawn)
        with pytest.raises(InterruptedError):
            asyncio.run(mlx_runner.run_mlx_generation(
                "x", 256, 256, 9, 1, 24, output_path="/tmp/o.mp4", venv_python="py",
                model_repo_id=str(tmp_path), **options,
            ))
        return seen

    return read


def _library_mode(tmp_path: Path, bits: int) -> str:
    """What the library does with a LoRA on a layer of this width, in the current environment."""
    path = tmp_path / "lora.safetensors"
    layer = "transformer_blocks.0.attn1.to_q"
    mx.save_safetensors(str(path), {
        f"diffusion_model.{layer}.lora_A.weight": mx.zeros((4, 128)),
        f"diffusion_model.{layer}.lora_B.weight": mx.zeros((128, 4)),
    })
    weights = {
        f"{layer}.weight": mx.zeros((128, 128 * bits // 32), dtype=mx.uint32),
        f"{layer}.scales": mx.zeros((128, 2)),
    }
    return resolve_lora_mode(lora_mode_from_env(), [str(path)], weights)


@pytest.mark.parametrize(
    ("bits", "ram_gb", "mode"),
    [(8, 32.0, "unfused"), (8, 64.0, "fused"), (4, 32.0, "unfused"), (4, 64.0, "unfused")],
)
def test_mode_the_library_ends_up_with(
    child_env, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, bits: int, ram_gb: float, mode: str,
) -> None:
    value = child_env(ram_gb, **LORA).get(ENV)
    if value is not None:
        monkeypatch.setenv(ENV, value)
    assert _library_mode(tmp_path, bits) == mode


@pytest.mark.parametrize("options", [LORA, IC_LORA])
@pytest.mark.parametrize(
    ("ram_gb", "value"), [(32.0, "unfused"), (36.0, "unfused"), (48.0, None), (64.0, None)],
)
def test_loras_are_not_fused_when_memory_is_short(
    child_env, options: dict, ram_gb: float, value: str | None,
) -> None:
    assert child_env(ram_gb, **options).get(ENV) == value


@pytest.mark.parametrize("ram_gb", [32.0, 64.0])
def test_nothing_changes_without_a_lora(child_env, ram_gb: float) -> None:
    assert ENV not in child_env(ram_gb)


def test_block_streaming_keeps_the_library_choice(child_env) -> None:
    assert ENV not in child_env(32.0, low_ram=True, **LORA)


def test_the_user_setting_wins(child_env, monkeypatch: pytest.MonkeyPatch) -> None:
    child_env(32.0)  # the fixture cleared the variable
    monkeypatch.setenv(ENV, "fused")
    assert child_env(32.0, **LORA)[ENV] == "fused"
