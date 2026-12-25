"""Which files of a video model repo the app uses, and which are on this Mac.

The ``dgrauet/ltx-*-mlx*`` repos hold every variant of the weights: three transformers and two
distilled LoRAs on 2.3. A generation needs one transformer, so the app downloads the base files, and
the rest (``DEV``, ``LORA``) the first time a mode needs it.
"""

from __future__ import annotations

from pathlib import Path

from huggingface_hub import constants

# Parts of a repo that are downloaded on demand
DEV = "dev"  # dev transformer: one-stage, two-stage, audio-to-video, retake, extend
LORA = "lora"  # distilled LoRA, fused for stage 2, except in low-RAM mode

# Configs and tokenizers, a few MB, always downloaded
SMALL_FILES = ["*.json", "*.jinja", "LICENSE*", "README.md"]

# Sizes in decimal GB
_SHARED_23 = {
    "connector.safetensors": 6.34,
    "spatial_upscaler_x2_v1_1.safetensors": 1.0,
    "vae_decoder.safetensors": 0.81,
    "vae_encoder.safetensors": 0.64,
    "vocoder.safetensors": 0.26,
    "audio_vae.safetensors": 0.11,
}
_SHARED_25 = {
    "connector.safetensors": 4.03,
    "spatial_upscaler_x2_v1_0.safetensors": 1.0,
    "temporal_upscaler_x2_v1_0.safetensors": 0.26,
    "vae_decoder_av.safetensors": 0.83,
    "vae_decoder_conv.safetensors": 0.81,
    "vae_encoder_av.safetensors": 0.64,
    "vae_encoder_conv.safetensors": 0.64,
    "vocoder.safetensors": 0.26,
    "audio_vae.safetensors": 0.11,
    "duration_head.safetensors": 0.0,
}


def _repo_23(transformer_gb: float) -> dict[str, dict[str, float]]:
    return {
        "": {"transformer-distilled-1.1.safetensors": transformer_gb, **_SHARED_23},
        DEV: {"transformer-dev.safetensors": transformer_gb},
        LORA: {"ltx-2.3-22b-distilled-lora-384-1.1.safetensors": 7.61},
    }


def _repo_25(transformer_gb: float, text_encoder_gb: float) -> dict[str, dict[str, float]]:
    return {
        "": {
            "transformer-distilled.safetensors": transformer_gb,
            "text_encoder.safetensors": text_encoder_gb,
            **_SHARED_25,
        },
        DEV: {"transformer-dev.safetensors": transformer_gb},
        LORA: {"ltx-2.5-22b-distilled-lora-450-bf16.safetensors": 8.9},
    }


# repo -> part ("" = base) -> file -> size
_FILES = {
    "dgrauet/ltx-2.3-mlx-q8": _repo_23(20.6),
    "dgrauet/ltx-2.3-mlx-q4": _repo_23(11.32),
    "dgrauet/ltx-2.3-mlx": _repo_23(37.99),
    "dgrauet/ltx-2.5-mlx-q8": _repo_25(20.6, 16.01),
    "dgrauet/ltx-2.5-mlx-q4": _repo_25(11.32, 10.56),
}

# Other names the library accepts for a file: older versions, and packs with one transformer
_ALTERNATIVES = {
    "transformer-distilled-1.1.safetensors": (
        "transformer-distilled*.safetensors", "transformer.safetensors",
    ),
    "transformer-distilled.safetensors": (
        "transformer-distilled*.safetensors", "transformer.safetensors",
    ),
    "ltx-2.3-22b-distilled-lora-384-1.1.safetensors": (
        "ltx-2.3-22b-distilled-lora-384*.safetensors",
    ),
    "spatial_upscaler_x2_v1_1.safetensors": (
        "spatial_upscaler_x2_v1_1*.safetensors", "ltx-2.3-spatial-upscaler-x2*.safetensors",
    ),
}


def parts_for(mode: str, *, low_ram: bool) -> tuple[str, ...]:
    """Parts a run needs besides the base files.

    Args:
        mode: A pipeline type, or ``a2v`` / ``retake`` / ``extend`` / ``ic-lora`` / ``training``.
        low_ram: Stage 2 then streams the distilled transformer instead of fusing the LoRA.
    """
    if mode in ("one-stage", "retake", "extend"):
        return (DEV,)
    if mode in ("two-stage", "two-stage-hq", "a2v"):
        return (DEV,) if low_ram else (DEV, LORA)
    # ic-lora included, on 2.3 and 2.5: both stages run the distilled transformer. The IC-LoRA
    # itself is a model of its own.
    return ()


def part_files(repo: str, part: str = "") -> dict[str, float]:
    """Every file of a part, on this Mac or not, with its size in GB."""
    return dict(_FILES[repo][part])


def cached_snapshot(repo: str) -> Path | None:
    """Folder of the current revision of a repo in the models folder, complete or not."""
    root = Path(constants.HF_HUB_CACHE) / ("models--" + repo.replace("/", "--"))
    try:
        snapshot = root / "snapshots" / (root / "refs" / "main").read_text().strip()
    except OSError:
        return None
    return snapshot if snapshot.is_dir() else None


def repo_of(model: str) -> str | None:
    """Catalog repo of a model given by repo ID, or by the path of its current snapshot."""
    if model in _FILES:
        return model
    if not Path(model).is_absolute():
        return None
    for repo in _FILES:
        snapshot = cached_snapshot(repo)
        if snapshot is not None and snapshot.resolve() == Path(model).resolve():
            return repo
    return None


def missing_files(repo: str, part: str = "", folder: Path | None = None) -> dict[str, float]:
    """Files of a part that are not on this Mac, with their size in GB.

    A file counts only once it is complete: the Hub library links it at the end of its download.

    Args:
        repo: A catalog repo.
        part: ``DEV``, ``LORA``, or "" for the base files.
        folder: Look there instead of in the current snapshot of the repo.
    """
    folder = folder or cached_snapshot(repo)
    files = _FILES[repo][part]
    if folder is None:
        return dict(files)

    def present(name: str) -> bool:
        patterns = _ALTERNATIVES.get(name, (name,))
        return any(f.is_file() for pattern in patterns for f in folder.glob(pattern))

    return {name: size for name, size in files.items() if not present(name)}


def missing_in_pack(folder: Path, family: str, part: str) -> list[str]:
    """Same check for a local pack, which can come from any repo of its family."""
    repo = "dgrauet/ltx-2.5-mlx-q8" if family == "2.5" else "dgrauet/ltx-2.3-mlx-q8"
    return list(missing_files(repo, part, folder))
