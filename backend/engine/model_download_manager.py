"""Model download and disk management for LTX Desktop.

Handles model discovery (checking download status on disk), downloading
models via huggingface_hub, tracking download progress, and deleting
models to free disk space.
"""

from __future__ import annotations

import logging
import re
import shutil
import threading
from pathlib import Path
from typing import Any

from huggingface_hub import DeleteCacheStrategy, constants
from huggingface_hub.utils import WeakFileLock

from engine import local_models, model_files
from engine.download_progress import STALLED_AFTER_S, DownloadProgress
from engine.model_family import FAMILY_23, FAMILY_25, capabilities, detect_family

log = logging.getLogger(__name__)

# Partial files. Since huggingface_hub 1.20 each attempt has its own name and none is ever resumed.
_DEAD_PARTIAL = re.compile(r"(.+)\.[0-9a-f]{8}\.incomplete")
# Older versions, this app up to 0.2.4 included, used one name per file and could resume it.
_ANY_PARTIAL = re.compile(r"(.+?)(?:\.[0-9a-f]{8})?\.incomplete")

# Text encoder of the LTX-2.3 models, and prompt enhancer of every model
TEXT_ENCODER_ID = "gemma-3-12b-it-4bit"
# IC-LoRA used on LTX-2.3 when a request names none. LTX-2.5 has no general-purpose one.
DEFAULT_IC_LORA_ID = "ltx-2.3-ic-lora-union-control"

# Known model definitions: id -> metadata. ``size_gb`` is what a download really transfers, in
# decimal GB. Video models have none: their files and sizes are in ``model_files``. ``family`` is
# the LTX version of a video model, or the one an IC-LoRA was made for.
_KNOWN_MODELS: list[dict[str, Any]] = [
    {
        "id": "ltx-2.3-mlx-q8",
        "name": "LTX-2.3 (int8)",
        "description": "Recommended. Best quality/size balance. 8-step distilled, int8 quantized.",
        "model_type": "video_generator",
        "hf_repo": "dgrauet/ltx-2.3-mlx-q8",
        "family": FAMILY_23,
    },
    {
        "id": "ltx-2.3-mlx-q4",
        "name": "LTX-2.3 (int4)",
        "description": "Smaller and faster. Some quality loss. 8-step distilled, int4 quantized.",
        "model_type": "video_generator",
        "hf_repo": "dgrauet/ltx-2.3-mlx-q4",
        "family": FAMILY_23,
    },
    {
        "id": "ltx-2.3-mlx",
        "name": "LTX-2.3 (bf16)",
        "description": "Full precision. Best quality, largest size. Requires 64GB+ RAM.",
        "model_type": "video_generator",
        "hf_repo": "dgrauet/ltx-2.3-mlx",
        "family": FAMILY_23,
    },
    {
        "id": "ltx-2.5-mlx-q8",
        "name": "LTX-2.5 (int8)",
        "description": (
            "LTX-2.5: multishot, auto duration, keyframe slots. Gemma 4 text encoder built in. "
            "Low-RAM streaming is forced on 32 GB Macs. Gated: needs an HF token and licence."
        ),
        "model_type": "video_generator",
        "hf_repo": "dgrauet/ltx-2.5-mlx-q8",
        "family": FAMILY_25,
        "gated": True,
    },
    {
        "id": "ltx-2.5-mlx-q4",
        "name": "LTX-2.5 (int4)",
        "description": (
            "LTX-2.5, int4 quantized: smaller, some quality loss. Gemma 4 text encoder built in. "
            "Gated: needs an HF token and licence."
        ),
        "model_type": "video_generator",
        "hf_repo": "dgrauet/ltx-2.5-mlx-q4",
        "family": FAMILY_25,
        "gated": True,
    },
    {
        "id": "ltx-2.5-dfr-detailing-lora",
        "name": "LTX-2.5 DFR Detailing LoRA",
        "description": (
            "Official detailing IC-LoRA used by the experimental DFR pipeline (maximum detail on "
            "LTX-2.5). Gated: needs an HF token and licence."
        ),
        "size_gb": 0.3,
        "model_type": "upscaler",
        "hf_repo": "Lightricks/LTX-2.5-22b-IC-LoRA-Pixel-Spatial-Upscaler",
        "hf_allow_patterns": ["ltx-2.5-22b-ic-lora-pixel-spatial-upscaler-x2-1.0.safetensors"],
        "gated": True,
    },
    {
        "id": "gemma-3-12b-it-4bit",
        "name": "Gemma 3 12B IT (4-bit)",
        "description": (
            "Text encoder for LTX-2.3 video generation, and the prompt enhancer for every model."
        ),
        "size_gb": 8.1,
        "model_type": "text_encoder",
        "hf_repo": "mlx-community/gemma-3-12b-it-4bit",
        # Both shards: the small config.json arrives first and proves nothing.
        "check_files": ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"],
    },
    {
        "id": "ltx-2.3-spatial-upscaler",
        "name": "LTX-2.3 Spatial Upscaler",
        "description": "Neural 2x upscaler for video frames. Used in two-stage pipeline for higher resolution output.",
        "size_gb": 1.0,
        "model_type": "upscaler",
        "hf_repo": "Lightricks/LTX-2.3",
        "hf_allow_patterns": ["ltx-2.3-spatial-upscaler-x2-1.0.safetensors"],
    },
    {
        "id": "ltx-2.3-ic-lora-union-control",
        "name": "LTX-2.3 IC-LoRA Union Control",
        "description": "IC-LoRA for control conditioning (depth/pose/edges) via a reference video.",
        "size_gb": 0.65,
        "model_type": "ic-lora",
        "hf_repo": "Lightricks/LTX-2.3-22b-IC-LoRA-Union-Control",
        "hf_allow_patterns": ["ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors"],
        "family": FAMILY_23,
    },
    # --- Creative Lab IC-LoRAs (Lightricks/ltx-23-creative-lab collection) ---
    # Most of these are gated repos; downloading requires accepting the model
    # gate on huggingface.co and an HF token available to the backend at runtime.
    {
        "id": "ltx-2.3-ic-lora-day-to-night",
        "name": "IC-LoRA Day-to-Night",
        "description": "Transforms daytime footage into nighttime lighting and atmosphere.",
        "size_gb": 0.33,
        "model_type": "ic-lora",
        "hf_repo": "Lightricks/LTX-2.3-22b-IC-LoRA-Day-To-Night",
        "hf_allow_patterns": ["ltx-2.3-22b-ic-lora-day-to-night-0.9.safetensors"],
        "family": FAMILY_23,
        "gated": True,
    },
    {
        "id": "ltx-2.3-ic-lora-colorization",
        "name": "IC-LoRA Colorization",
        "description": "Adds color to black-and-white video.",
        "size_gb": 0.91,
        "model_type": "ic-lora",
        "hf_repo": "Lightricks/LTX-2.3-22b-IC-LoRA-Colorization",
        "hf_allow_patterns": ["ltx-2.3-22b-ic-lora-colorization-0.9.safetensors"],
        "family": FAMILY_23,
        "gated": True,
    },
    {
        "id": "ltx-2.3-ic-lora-decompression",
        "name": "IC-LoRA Decompression",
        "description": "Removes compression artifacts from video.",
        "size_gb": 0.91,
        "model_type": "ic-lora",
        "hf_repo": "Lightricks/LTX-2.3-22b-IC-LoRA-Decompression",
        "hf_allow_patterns": ["ltx-2.3-22b-ic-lora-decompression-0.9.safetensors"],
        "family": FAMILY_23,
        "gated": True,
    },
    {
        "id": "ltx-2.3-ic-lora-deblur",
        "name": "IC-LoRA Deblur",
        "description": "Sharpens out-of-focus or blurry video.",
        "size_gb": 0.91,
        "model_type": "ic-lora",
        "hf_repo": "Lightricks/LTX-2.3-22b-IC-LoRA-Deblur",
        "hf_allow_patterns": ["ltx-2.3-22b-ic-lora-deblur-0.9.safetensors"],
        "family": FAMILY_23,
        "gated": True,
    },
    {
        "id": "ltx-2.3-ic-lora-cross-eyed",
        "name": "IC-LoRA Cross-Eyed",
        "description": "Applies a cross-eyed stereoscopic effect (text-to-video capable).",
        "size_gb": 0.33,
        "model_type": "ic-lora",
        "hf_repo": "Lightricks/LTX-2.3-22b-IC-LoRA-Cross-Eyed",
        "hf_allow_patterns": ["ltx-2.3-22b-ic-lora-cross-eyed-0.9.safetensors"],
        "family": FAMILY_23,
        "gated": True,
    },
    {
        "id": "ltx-2.3-ic-lora-water-simulation",
        "name": "IC-LoRA Water Simulation",
        "description": "Generates water visual effects.",
        "size_gb": 0.91,
        "model_type": "ic-lora",
        "hf_repo": "Lightricks/LTX-2.3-22b-IC-LoRA-Water-Simulation",
        "hf_allow_patterns": ["ltx-2.3-22b-ic-lora-water-simulation-0.9.safetensors"],
        "family": FAMILY_23,
        "gated": True,
    },
    {
        "id": "ltx-2.3-ic-lora-ingredients",
        "name": "IC-LoRA Ingredients",
        "description": "Converts reference sheets into video.",
        "size_gb": 1.31,
        "model_type": "ic-lora",
        "hf_repo": "Lightricks/LTX-2.3-22b-IC-LoRA-Ingredients",
        "hf_allow_patterns": ["ltx-2.3-22b-ic-lora-ingredients-0.9.safetensors"],
        "family": FAMILY_23,
        "gated": True,
    },
    {
        "id": "ltx-2.3-ic-lora-instant-shave",
        "name": "IC-LoRA Instant Shave",
        "description": "Removes facial hair from video.",
        "size_gb": 0.65,
        "model_type": "ic-lora",
        "hf_repo": "Lightricks/LTX-2.3-22b-IC-LoRA-Instant-Shave",
        "hf_allow_patterns": ["ltx-2.3-22b-ic-lora-instant-shave-0.9.safetensors"],
        "family": FAMILY_23,
        "gated": True,
    },
    {
        "id": "ltx-2.3-ic-lora-in-outpainting",
        "name": "IC-LoRA In/Outpainting",
        "description": "Extends or inpaints video frame boundaries.",
        "size_gb": 1.31,
        "model_type": "ic-lora",
        "hf_repo": "Lightricks/LTX-2.3-22b-IC-LoRA-In-Outpainting",
        "hf_allow_patterns": ["ltx-2.3-22b-ic-lora-in-outpainting-0.9.safetensors"],
        "family": FAMILY_23,
        "gated": True,
    },
    # --- IC-LoRAs for LTX-2.5 ---
    # Left out on purpose: Alpha-Gen only works with an empty prompt, SDR-To-HDR has its own
    # library pipeline, and Pixel-Spatial-Upscaler is the DFR detailing LoRA above.
    {
        "id": "ltx-2.5-ic-lora-colorization",
        "name": "LTX-2.5 IC-LoRA Colorization",
        "description": (
            "Adds color to black-and-white video. Describe the colors you want in the "
            "prompt."
        ),
        "size_gb": 0.91,
        "model_type": "ic-lora",
        "hf_repo": "Lightricks/LTX-2.5-22b-IC-LoRA-Colorization",
        "hf_allow_patterns": ["ltx-2.5-22b-ic-lora-colorization-0.9.safetensors"],
        "family": FAMILY_25,
        "gated": True,
    },
    {
        "id": "ltx-2.5-ic-lora-layout-to-render",
        "name": "LTX-2.5 IC-LoRA Layout-to-Render",
        "description": (
            "Turns a grey 3D viewport animation or playblast into a finished shot. Describe "
            "the look in the prompt."
        ),
        "size_gb": 1.31,
        "model_type": "ic-lora",
        "hf_repo": "Lightricks/LTX-2.5-22b-IC-LoRA-Layout-To-Render",
        "hf_allow_patterns": ["ltx-2.5-22b-ic-lora-layout-to-render-1.0.safetensors"],
        "family": FAMILY_25,
        "gated": True,
    },
    {
        "id": "ltx-2.5-ic-lora-day-to-night",
        "name": "LTX-2.5 IC-LoRA Day-to-Night",
        "description": "Turns daytime footage into the same shot at night.",
        "size_gb": 0.33,
        "model_type": "ic-lora",
        "hf_repo": "Lightricks/LTX-2.5-22b-IC-LoRA-Day-To-Night",
        "hf_allow_patterns": ["ltx-2.5-22b-ic-lora-day-to-night-0.9.safetensors"],
        "family": FAMILY_25,
        "gated": True,
    },
    {
        "id": "ltx-2.5-ic-lora-deblur",
        "name": "LTX-2.5 IC-LoRA Deblur",
        "description": "Sharpens out-of-focus video. Not for motion blur.",
        "size_gb": 0.91,
        "model_type": "ic-lora",
        "hf_repo": "Lightricks/LTX-2.5-22b-IC-LoRA-Deblur",
        "hf_allow_patterns": ["ltx-2.5-22b-ic-lora-deblur-0.9.safetensors"],
        "family": FAMILY_25,
        "gated": True,
    },
    {
        "id": "ltx-2.5-ic-lora-decompression",
        "name": "LTX-2.5 IC-LoRA Decompression",
        "description": "Removes compression artifacts from low-bitrate video.",
        "size_gb": 0.91,
        "model_type": "ic-lora",
        "hf_repo": "Lightricks/LTX-2.5-22b-IC-LoRA-Decompression",
        "hf_allow_patterns": ["ltx-2.5-22b-ic-lora-decompression-0.9.safetensors"],
        "family": FAMILY_25,
        "gated": True,
    },
    {
        "id": "ltx-2.5-ic-lora-restore",
        "name": "LTX-2.5 IC-LoRA Restore",
        "description": (
            "Restores and colors old or damaged footage. Made for frames of about "
            "960x544."
        ),
        "size_gb": 1.71,
        "model_type": "ic-lora",
        "hf_repo": "Lightricks/LTX-2.5-22b-IC-LoRA-Restore",
        "hf_allow_patterns": ["ltx-2.5-22b-ic-lora-restore-1.0.safetensors"],
        "family": FAMILY_25,
        "gated": True,
    },
    {
        "id": "ltx-2.5-ic-lora-refine-details",
        "name": "LTX-2.5 IC-LoRA Refine Details",
        "description": (
            "Adds fine texture to soft or generated video. Made for frames of about "
            "1024x576."
        ),
        "size_gb": 1.31,
        "model_type": "ic-lora",
        "hf_repo": "Lightricks/LTX-2.5-22b-IC-LoRA-Refine-Details",
        "hf_allow_patterns": ["ltx-2.5-22b-ic-lora-refine-details-1.0.safetensors"],
        "family": FAMILY_25,
        "gated": True,
    },
    {
        "id": "ltx-2.5-ic-lora-clean-plate",
        "name": "LTX-2.5 IC-LoRA Clean Plate",
        "description": (
            "Removes people and vehicles from a shot. Describe the empty scene in the "
            "prompt."
        ),
        "size_gb": 0.33,
        "model_type": "ic-lora",
        "hf_repo": "Lightricks/LTX-2.5-22b-IC-LoRA-Clean-Plate",
        "hf_allow_patterns": ["ltx-2.5-22b-ic-lora-clean-plate-1.0.safetensors"],
        "family": FAMILY_25,
        "gated": True,
    },
    {
        "id": "ltx-2.5-ic-lora-water-simulation",
        "name": "LTX-2.5 IC-LoRA Water Simulation",
        "description": 'Adds water to a dry shot. Write "ADD WATER" in the prompt.',
        "size_gb": 0.91,
        "model_type": "ic-lora",
        "hf_repo": "Lightricks/LTX-2.5-22b-IC-LoRA-Water-Simulation",
        "hf_allow_patterns": ["ltx-2.5-22b-ic-lora-water-simulation-0.9.safetensors"],
        "family": FAMILY_25,
        "gated": True,
    },
    {
        "id": "ltx-2.5-ic-lora-ingredients",
        "name": "LTX-2.5 IC-LoRA Ingredients",
        "description": (
            "Keeps characters, props and places from a reference sheet, given as a still "
            "video of at least 121 frames."
        ),
        "size_gb": 1.31,
        "model_type": "ic-lora",
        "hf_repo": "Lightricks/LTX-2.5-22b-IC-LoRA-Ingredients",
        "hf_allow_patterns": ["ltx-2.5-22b-ic-lora-ingredients-0.9.safetensors"],
        "family": FAMILY_25,
        "gated": True,
    },
]


def _real_files(*paths: Path) -> dict[Path, int]:
    """Size of the real files behind everything in some directories, links followed.

    Each file is there once: the HF cache links every snapshot file to a blob, which can itself be
    a link to a store shared by all repos, and a registered local pack can be a folder of that
    cache.
    """
    files: dict[tuple[int, int], tuple[Path, int]] = {}
    for path in paths:
        if not path.exists():
            continue
        for f in path.rglob("*"):
            if f.is_file():
                stat = f.stat()
                files[stat.st_dev, stat.st_ino] = (f.resolve(), stat.st_size)
    return dict(files.values())


def _dir_size_gb(*paths: Path) -> float:
    """Space used by directories, in decimal GB like Finder."""
    return sum(_real_files(*paths).values()) / 1e9


def _ignore_already_deleted(function: Any, path: str, error: BaseException) -> None:
    """On exFAT drives, deleting a file also deletes its ``._`` companion, listed before."""
    if not isinstance(error, FileNotFoundError):
        raise error


def _repo_cache_dir(repo: str) -> Path:
    """Folder of a HF repo in the models folder, which can change while the app runs."""
    return Path(constants.HF_HUB_CACHE) / ("models--" + repo.replace("/", "--"))


def _delete_repo_blobs(repo_dir: Path) -> None:
    """Delete the files of a HF repo, and those of the shared store that no other repo uses.

    Recent ``hf`` versions keep large files in ``hub/blobs``, for all repos, with a list of the
    repos that use each one. The library checks that list under a lock, and keeps a file when in
    doubt. Its strategy is built by hand because ``scan_cache_dir().delete_revisions()`` refuses
    repos with a broken link, and fails on the ``._`` files of exFAT drives.
    """
    DeleteCacheStrategy(
        expected_freed_size=0,
        blobs=frozenset(repo_dir.glob("blobs/[!.]*")),
        refs=frozenset(),
        repos=frozenset(),
        snapshots=frozenset(),
        cache_dir=repo_dir.parent,
    ).execute()


def _delete_partial_files(repo: str, pattern: re.Pattern[str]) -> None:
    """Delete what interrupted downloads of a HF repo left behind.

    The library starts an interrupted file again under a new name, so quitting the app during a
    download would leave up to 20 GB each time. It holds the lock of a file while it writes it: a
    locked one belongs to a running download, of this app or of another tool, and is kept.

    Args:
        repo: HF repo ID.
        pattern: Names to delete; its first group is the name of the lock.
    """
    repo_dir = _repo_cache_dir(repo)
    locks = repo_dir.parent / ".locks" / repo_dir.name
    for partial in repo_dir.glob("blobs/[!.]*.incomplete"):
        match = pattern.fullmatch(partial.name)
        if match is None:
            continue
        try:
            size = partial.stat().st_size
            locks.mkdir(parents=True, exist_ok=True)
            with WeakFileLock(locks / f"{match[1]}.lock", timeout=0.1):
                partial.unlink()
        except TimeoutError:
            log.info("Kept %s: a download is writing it", partial)
        except OSError as e:
            log.warning("Could not delete the partial download %s: %s", partial, e)
        else:
            log.info("Deleted the partial download %s, freed %.2f GB", partial, size / 1e9)


def _is_downloaded(model_def: dict[str, Any]) -> bool:
    """Check if a model is fully downloaded by verifying key files exist in cache."""
    try:
        from huggingface_hub import try_to_load_from_cache

        repo = model_def["hf_repo"]
        if model_def["model_type"] in ("video_generator", "extra"):
            return not model_files.missing_files(repo, model_def.get("part", ""))

        # Partial downloads (upscaler) and sharded weights: every listed file must be there
        required = model_def.get("hf_allow_patterns") or model_def.get("check_files")
        if required:
            for fn in required:
                cached = try_to_load_from_cache(repo, fn)
                if not cached or not isinstance(cached, str):
                    return False
            return True

        cached = try_to_load_from_cache(repo, "config.json")
        return cached is not None and isinstance(cached, str)

    except Exception:
        return False


def resolve_ic_lora_path(model_id: str | None = None) -> str | None:
    """Return the local ``.safetensors`` path of a downloaded IC-LoRA, or None.

    Args:
        model_id: A known IC-LoRA model id (see ``_KNOWN_MODELS``). When None,
            defaults to the Union-Control IC-LoRA.

    Returns:
        The cached path if the IC-LoRA's safetensors file is present in the HF
        cache, else None (not downloaded, or unknown/non-ic-lora id).
    """
    from huggingface_hub import try_to_load_from_cache

    if model_id is None:
        model_id = DEFAULT_IC_LORA_ID
    entry = next((m for m in _KNOWN_MODELS if m["id"] == model_id), None)
    if entry is None or entry.get("model_type") != "ic-lora":
        return None
    patterns = entry.get("hf_allow_patterns") or []
    if not patterns:
        return None
    cached = try_to_load_from_cache(entry["hf_repo"], patterns[0])
    return cached if isinstance(cached, str) else None


def free_disk_gb() -> float:
    """Free space, in decimal GB, on the volume that holds the models."""
    path = Path(constants.HF_HUB_CACHE)
    while not path.exists() and path != path.parent:
        path = path.parent
    return round(shutil.disk_usage(path).free / 1e9, 1)


def _public_entry(m: dict[str, Any], *, downloaded: bool, size_gb: float) -> dict[str, Any]:
    """API-facing view of a catalog or local entry."""
    entry = {
        "id": m["id"],
        "name": m["name"],
        "description": m["description"],
        "size_gb": size_gb,
        "model_type": m["model_type"],
        "downloaded": downloaded,
        "hf_repo": m["hf_repo"],
        "source": m.get("source", "hf"),
        "gated": m.get("gated", False),
        "family": m.get("family"),
        "capabilities": (
            capabilities(m["family"]) if m["model_type"] == "video_generator" else None
        ),
    }
    return entry


def _local_entries() -> list[dict[str, Any]]:
    """Registered local packs, shaped like catalog entries."""
    entries = []
    for reg in local_models.list_local():
        path = Path(reg["path"])
        entries.append({
            "id": reg["id"],
            "name": f"{reg['name']} (local)",
            "description": f"Local model pack: {path}",
            "size_gb": 0.0,
            "model_type": "video_generator",
            "hf_repo": str(path),
           "family": detect_family(path),
            "source": "local",
            "_present": path.is_dir(),
        })
    return entries


_EXTRA_LABELS = {
    model_files.DEV: ("dev weights", "For the dev pipelines, audio-to-video, retake and extend."),
    model_files.LORA: ("stage 2 LoRA", "For the two-stage pipelines and audio-to-video."),
}


def _extras() -> list[dict[str, Any]]:
    """Parts of the video models that are downloaded the first time a mode needs them."""
    return [
        {
            "id": f"{m['id']}:{part}",
            "name": f"{m['name']} {label}",
            "description": description,
            "model_type": "extra",
            "hf_repo": m["hf_repo"],
            "part": part,
            "gated": m.get("gated", False),
        }
        for m in _KNOWN_MODELS if m["model_type"] == "video_generator"
        for part, (label, description) in _EXTRA_LABELS.items()
    ]


def _download_gb(m: dict[str, Any]) -> float:
    """What downloading a catalog entry would transfer: only the files that are missing."""
    if "size_gb" in m:
        return m["size_gb"]
    return round(sum(model_files.missing_files(m["hf_repo"], m.get("part", "")).values()), 2)


def _plan_download(
    progress: DownloadProgress,
    model_def: dict[str, Any],
    request: dict[str, Any],
    present: list[str],
) -> None:
    """Tell the progress how much there is to download, and how much of it is already on disk.

    Asks the library, which knows the exact sizes and the files it can reuse. The catalog, rounded,
    replaces it when that fails: the download itself then reports what is wrong.

    Args:
        progress: Progress of this download.
        model_def: Catalog entry of the model.
        request: Arguments of the ``snapshot_download`` call.
        present: Files of the model that are already there, and not in the request.
    """
    from huggingface_hub import snapshot_download

    patterns = request["allow_patterns"]
    if patterns is not None:
        patterns = [*patterns, *present]
    try:
        files = snapshot_download(**{**request, "allow_patterns": patterns}, dry_run=True)
        total = sum(f.file_size or 0 for f in files)
        cached = sum(f.file_size or 0 for f in files if f.is_cached)
        if total == 0:
            raise ValueError("the Hub gave no file size")
    except Exception as e:
        log.warning("Sizes of %s from the catalog: %s", model_def["hf_repo"], e)
        left = _download_gb(model_def)
        size = left
        if "size_gb" not in model_def:
            parts = model_files.part_files(model_def["hf_repo"], model_def.get("part", ""))
            size = sum(parts.values())
        total, cached = round(size * 1e9), round((size - left) * 1e9)
    progress.set_plan(total=total, present=cached)


def _find(model_id: str) -> dict[str, Any] | None:
    for m in [*_KNOWN_MODELS, *_extras(), *_local_entries()]:
        if m["id"] == model_id:
            return m
    return None


class ModelDownloadManager:
    """Manages model listing, downloading, and deletion."""

    def __init__(self) -> None:
        self._downloads: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def list_models(self, *, measure: bool = True) -> list[dict[str, Any]]:
        """Return list of all known models with download status.

        Args:
            measure: Replace the catalog size of downloaded models by their size on disk (walks
                their files).

        Returns:
            List of dicts with id, name, description, size_gb, model_type,
            downloaded, hf_repo.
        """
        result = []
        for m in _KNOWN_MODELS:
            downloaded = _is_downloaded(m)
            actual_size = _download_gb(m)
            if downloaded and measure:
                disk_size = _dir_size_gb(_repo_cache_dir(m["hf_repo"]))
                if disk_size > 0.1:
                    actual_size = round(disk_size, 2)
            result.append(_public_entry(m, downloaded=downloaded, size_gb=actual_size))
        for m in _local_entries():
            present = m["_present"]
            size = round(_dir_size_gb(Path(m["hf_repo"])), 2) if present and measure else 0.0
            result.append(_public_entry(m, downloaded=m["_present"], size_gb=size))
        return result

    def total_disk_gb(self) -> float:
        """Space used by every downloaded model and local pack, shared files counted once."""
        cached = [_repo_cache_dir(m["hf_repo"]) for m in _KNOWN_MODELS if _is_downloaded(m)]
        local = [Path(m["hf_repo"]) for m in _local_entries()]
        return _dir_size_gb(*cached, *local)

    def video_model_repos(self) -> list[str]:
        """HF repo IDs, then local pack directories, of every known video model."""
        known = [*_KNOWN_MODELS, *_local_entries()]
        return [m["hf_repo"] for m in known if m["model_type"] == "video_generator"]

    def downloading_ids(self) -> set[str]:
        """IDs of the models being downloaded right now."""
        with self._lock:
            return {
                d["model_id"] for d in self._downloads.values()
                if d["status"] in ("pending", "downloading")
            }

    def downloading_repos(self) -> set[str]:
        """HF repo IDs whose base files are being downloaded right now, so not usable yet."""
        ids = self.downloading_ids()
        return {m["hf_repo"] for m in _KNOWN_MODELS if m["id"] in ids}

    def get_model(self, model_id: str) -> dict[str, Any] | None:
        """Get model info by ID, or None if unknown.

        Args:
            model_id: The model identifier.

        Returns:
            Model info dict or None.
        """
        m = _find(model_id)
        if m is None:
            return None
        if m.get("source") == "local":
            size = round(_dir_size_gb(Path(m["hf_repo"])), 2) if m["_present"] else 0.0
            return _public_entry(m, downloaded=m["_present"], size_gb=size)
        return _public_entry(m, downloaded=_is_downloaded(m), size_gb=_download_gb(m))

    def start_download(self, download_id: str, model_id: str) -> None:
        """Initialize download tracking entry.

        Args:
            download_id: Unique download tracking ID.
            model_id: The model to download.
        """
        with self._lock:
            self._downloads[download_id] = {
                "download_id": download_id,
                "model_id": model_id,
                "status": "pending",
                "error": None,
                "progress": DownloadProgress(),
            }

    def download_model(self, download_id: str, model_id: str) -> None:
        """Download a model from HuggingFace Hub. Blocking call.

        Uses huggingface_hub snapshot_download with the current models folder. Files completed by
        an earlier attempt are kept; the library starts an interrupted file again, so what is left
        of it is deleted first.

        Args:
            download_id: Tracking ID for progress updates.
            model_id: The model to download.

        Raises:
            ValueError: If model_id is unknown.
            RuntimeError: If download fails.
        """
        model_def = _find(model_id)
        if model_def is None or model_def.get("source") == "local":
            raise ValueError(f"Unknown model: {model_id}")

        with self._lock:
            self._downloads[download_id]["status"] = "downloading"
            progress: DownloadProgress = self._downloads[download_id]["progress"]

        try:
            from huggingface_hub import snapshot_download

            hf_repo = model_def["hf_repo"]
            _delete_partial_files(hf_repo, _ANY_PARTIAL)
            allow_patterns = model_def.get("hf_allow_patterns")
            revision = None
            present: list[str] = []
            if model_def["model_type"] in ("video_generator", "extra"):
                part = model_def.get("part", "")
                missing = model_files.missing_files(hf_repo, part)
                allow_patterns = [*missing, *model_files.SMALL_FILES]
                # Stay on the revision already there: a newer one gets its own folder, without the
                # files downloaded before, even when only the model card changed.
                snapshot = model_files.cached_snapshot(hf_repo)
                if snapshot:
                    revision = snapshot.name
                    names = model_files.part_files(hf_repo, part)
                    present = [name for name in names if (snapshot / name).is_file()]
            request = {
                "repo_id": hf_repo,
                "revision": revision,
                "allow_patterns": allow_patterns,
                "tqdm_class": progress.tqdm_class(),
            }
            _plan_download(progress, model_def, request, present)
            snapshot_download(**request)

            # Verify the download is complete (safetensors files exist in snapshot)
            if not _is_downloaded(model_def):
                raise RuntimeError(
                    f"Files of {hf_repo} are still missing. If this happens again, the copy on "
                    f"this Mac is an older version: delete {_repo_cache_dir(hf_repo)} and "
                    "download it again."
                )

            progress.finish()
            with self._lock:
                self._downloads[download_id]["status"] = "completed"

            log.info("Download %s completed: %s", download_id, model_id)

        except Exception as e:
            log.error("Download %s failed: %s", download_id, e)
            with self._lock:
                self._downloads[download_id]["status"] = "failed"
                self._downloads[download_id]["error"] = str(e)
            raise

    def delete_interrupted_downloads(self) -> None:
        """Free the space of the downloads that were running when the app was last closed."""
        for repo in {m["hf_repo"] for m in _KNOWN_MODELS}:
            _delete_partial_files(repo, _DEAD_PARTIAL)

    def fail_download(self, download_id: str, error: str) -> None:
        """Mark a download as failed.

        Args:
            download_id: The download tracking ID.
            error: Error message.
        """
        with self._lock:
            if download_id in self._downloads:
                self._downloads[download_id]["status"] = "failed"
                self._downloads[download_id]["error"] = error

    def get_download_status(self, download_id: str) -> dict[str, Any] | None:
        """Get current download progress.

        Args:
            download_id: The download tracking ID.

        Returns:
            Download status dict or None if unknown.
        """
        with self._lock:
            download = self._downloads.get(download_id)
            if download is None:
                return None
            status = {**download, **download["progress"].snapshot(), "waiting": False}
            if download["status"] not in ("pending", "downloading"):
                return {**status, "speed_bytes_per_s": 0.0, "eta_s": None, "stalled_s": None}
            if status["stalled_s"] is not None and any(
                other["status"] == "downloading" and other["progress"].silence_s() < STALLED_AFTER_S
                for other in self._downloads.values()
            ):
                # The connection works: hf_xet gives it to one download before the other.
                status |= {"stalled_s": None, "waiting": True}
            return status

    def delete_model(self, model_id: str) -> float:
        """Delete a downloaded model from disk, except the files another repo also uses.

        Args:
            model_id: The model to delete.

        Returns:
            Amount of disk space freed in GB.

        Raises:
            ValueError: If model_id is unknown.
            FileNotFoundError: If model is not downloaded.
        """
        model_def = None
        for m in _KNOWN_MODELS:
            if m["id"] == model_id:
                model_def = m
                break
        if model_def is None:
            local = _find(model_id)
            if local is not None and local.get("source") == "local":
                raise ValueError(
                    "Local model packs are never deleted from disk; unregister them instead"
                )
            raise ValueError(f"Unknown model: {model_id}")

        check_path = _repo_cache_dir(model_def["hf_repo"])
        if not check_path.exists():
            raise FileNotFoundError(f"Model not found on disk: {model_id}")

        files = _real_files(check_path)
        _delete_repo_blobs(check_path)
        shutil.rmtree(check_path, onexc=_ignore_already_deleted)
        freed = sum(size for f, size in files.items() if not f.exists()) / 1e9
        log.info("Deleted model %s at %s, freed %.2f GB", model_id, check_path, freed)
        return freed
