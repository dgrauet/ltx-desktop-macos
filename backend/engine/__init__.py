"""LTX Desktop macOS — MLX inference engine."""

from __future__ import annotations

import os

# macOS kills long GPU work while the display is active ("Impacting Interactivity"). This AGX driver
# setting relaxes that timeout; llama.cpp also sets it on every Mac. It must be set before Metal
# starts, hence before the imports below, and every subprocess inherits it. An explicit value wins.
# See https://github.com/ml-explore/mlx/issues/3267.
os.environ.setdefault("AGX_RELAX_CDM_CTXSTORE_TIMEOUT", "1")

from engine.memory_manager import (  # noqa: E402
    aggressive_cleanup,
    get_memory_stats,
    reset_peak_memory,
)
from engine.model_manager import ModelManager  # noqa: E402
from engine.pipelines.text_to_video import GenerationResult, TextToVideoPipeline  # noqa: E402

__all__ = [
    "aggressive_cleanup",
    "get_memory_stats",
    "reset_peak_memory",
    "ModelManager",
    "TextToVideoPipeline",
    "GenerationResult",
]
