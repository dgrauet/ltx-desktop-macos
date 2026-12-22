"""A2V gen kwargs, built inline by ``_run_a2v``, must bind to the pipeline's generate_and_save."""

from __future__ import annotations

import inspect

import pytest

from engine import generate_v23
from tests.test_t2v_kwargs import _args


@pytest.mark.parametrize("image", [None, "/tmp/i.png"])
def test_a2v_kwargs_bind(monkeypatch: pytest.MonkeyPatch, image: str | None) -> None:
    args = _args("distilled", mode="a2v", audio="/tmp/a.wav", audio_start=0.0, image=image,
                 image_strength=0.8, lora=None)
    cls, _ = generate_v23.resolve_pipeline(args)
    captured: dict = {}

    class FakePipeline:
        def load(self) -> None: ...

        def generate_and_save(self, **kwargs) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(generate_v23, "_report_memory", lambda label: None)
    generate_v23._run_a2v(FakePipeline(), args)

    inspect.signature(cls.generate_and_save).bind(None, **captured)
    if image is None:
        assert "images" not in captured
    else:
        assert [(i.path, i.frame_idx, i.strength) for i in captured["images"]] == [(image, 0, 0.8)]
