"""Retake and extend run the dev transformer, the one the app downloads for them."""

from __future__ import annotations

from pathlib import Path

import pytest
from engine import generate_v23
from ltx_pipelines_mlx import RetakePipeline

RUNS = {
    "retake": (generate_v23._run_retake, ["--retake-source", "in.mp4", "--retake-end-frame", "2"]),
    "extend": (generate_v23._run_extend, ["--extend-source", "in.mp4", "--extend-frames", "2"]),
}


class _Loaded(Exception):
    """Stops the run when the library loads a transformer."""


@pytest.mark.parametrize("mode", RUNS)
def test_dev_transformer_is_loaded_with_the_loras(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: str
) -> None:
    for name in ("dev", "distilled"):
        (tmp_path / f"transformer-{name}.safetensors").touch()
    loaded: list[tuple[str, list]] = []

    def load(self: RetakePipeline, path: Path) -> None:
        loaded.append((path.name, self._pending_loras))
        raise _Loaded

    monkeypatch.setattr(RetakePipeline, "_load_transformer_with_optional_streaming", load)
    monkeypatch.setattr(RetakePipeline, "_encode_text_with_negative", lambda *a: (None,) * 4)
    source = generate_v23.argparse.Namespace(height=512, width=768, num_frames=25, frame_rate=24.0)
    monkeypatch.setattr(RetakePipeline, "_encode_source_video", lambda *a: (None, None, source))

    run, extra = RUNS[mode]
    args = generate_v23._build_parser().parse_args(
        ["--mode", mode, "--prompt", "x", "--model-dir", str(tmp_path), "--lora", "a:0.5", *extra]
    )
    with pytest.raises(_Loaded):
        run(generate_v23._create_pipeline(args), args)
    assert loaded == [("transformer-dev.safetensors", [("a", 0.5)])]
