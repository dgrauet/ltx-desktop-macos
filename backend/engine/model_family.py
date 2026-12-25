"""LTX model family detection (2.3 vs 2.5) and per-family feature capabilities.

Detection mirrors ``ltx_pipelines_mlx.utils.generation.is_ltx25_pack`` — a 2.5
pack declares ``ff_bias: false`` in its transformer config, 2.3 packs omit it —
but reads the JSON directly so the API process never imports MLX.
"""

from __future__ import annotations

import json
import re
import struct
from pathlib import Path

FAMILY_23 = "2.3"
FAMILY_25 = "2.5"

_CONFIG_FILES = ("embedded_config.json", "config.json")
_MAX_HEADER_BYTES = 100_000_000  # limit of the safetensors format

# Feature availability per family (ltx-2-mlx 0.15.9):
# - TeaCache coefficients are calibrated for 2.3 only (the lib raises on 2.5).
# - The trainer is 2.3-only, so every LoRA of the library targets 2.3 (different latent
#   space — never apply to 2.5).
# - IC-LoRAs exist for both, each made for one family: see ``lora_family``.
# - auto-duration (DurationHead), generated keyframe slots and the diffusion
#   video decoder only exist on 2.5 packs.
# - DFR (diffusion fidelity rendering, experimental) is 2.5-only; it needs the
#   gated Lightricks/LTX-2.5-22b-IC-LoRA-Pixel-Spatial-Upscaler detailing LoRA.
# - prompt enhancement runs a standalone Gemma 3 in the app, so it works for both.
_CAPABILITIES: dict[str, dict[str, bool]] = {
    FAMILY_23: {
        "enhance": True,
        "loras": True,
        "ic_lora": True,
        "training": True,
        "teacache": True,
        "auto_duration": False,
        "generated_keyframes": False,
        "diffusion_decoder": False,
        "dfr": False,
    },
    FAMILY_25: {
        "enhance": True,
        "loras": False,
        "ic_lora": True,
        "training": False,
        "teacache": False,
        "auto_duration": True,
        "generated_keyframes": True,
        "diffusion_decoder": True,
        "dfr": True,
    },
}


def detect_family(model_dir: str | Path) -> str:
    """Return ``"2.5"`` for an LTX-2.5 pack directory, ``"2.3"`` otherwise.

    Unreadable or missing configs fall back to 2.3, like the lib's loader.
    """
    directory = Path(model_dir)
    for name in _CONFIG_FILES:
        path = directory / name
        if not path.is_file():
            continue
        try:
            config = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        transformer = config.get("transformer", config)
        if isinstance(transformer, dict) and transformer.get("ff_bias") is False:
            return FAMILY_25
        return FAMILY_23
    return FAMILY_23


def family_from_repo_name(repo: str) -> str:
    """Best-effort family for a repo id that is not on disk yet."""
    return FAMILY_25 if "ltx-2.5" in repo.lower() else FAMILY_23


def lora_family(path: str | Path) -> str | None:
    """Family a LoRA file was made for, such as ``"2.5"``, or None when nothing tells.

    The file name comes first, as Lightricks names its files after the family they are published
    for. The metadata of the file gives the version of the model it was trained on.
    """
    name = re.search(r"ltx[-_ ]?v?(\d\.\d)", Path(path).name, re.IGNORECASE)
    if name:
        return name[1]
    try:
        with open(path, "rb") as f:
            size = struct.unpack("<Q", f.read(8))[0]
            if size > _MAX_HEADER_BYTES:
                return None
            metadata = json.loads(f.read(size)).get("__metadata__", {})
        version = re.match(r"\d+\.\d+", metadata.get("model_version", ""))
    except (OSError, struct.error, ValueError, AttributeError, TypeError):
        return None
    return version[0] if version else None


def capabilities(family: str) -> dict[str, bool]:
    """Feature flags for a model family (copy — safe to mutate)."""
    return dict(_CAPABILITIES.get(family, _CAPABILITIES[FAMILY_23]))
