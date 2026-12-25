"""LTX Desktop macOS — FastAPI Backend.

Sprint 1: system endpoints, T2V generation, WebSocket progress.
Sprint 2: preview, I2V, intermediate frame streaming.
Sprint 4: LoRA management, audio (TTS/music/mix), video export, FCPXML export.
Sprint 5: Batch generation queue with priority management.
"""

from __future__ import annotations

import asyncio
import logging
import platform
import random
import re
import subprocess
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

import dataset_store
import history_store
import model_selection
import models_folder
import preset_manager
import training_store
from engine.lora_manager import LoRAManager
from engine.memory_manager import aggressive_cleanup, get_memory_stats, memory_pressure_monitor
from engine.memory_manager import system_ram_gb as _system_ram_gb
from engine.mlx_runner import (
    DEFAULT_MODEL_REPO,
    get_model_repo,
    get_python_binary,
    is_model_on_disk,
    run_prompt_enhance,
)
from engine import local_models, model_files
from engine.model_download_manager import (
    DEFAULT_IC_LORA_ID,
    TEXT_ENCODER_ID,
    ModelDownloadManager,
    free_disk_gb,
    resolve_ic_lora_path,
)
from engine.model_family import (
    FAMILY_23,
    FAMILY_25,
    capabilities,
    detect_family,
    family_from_repo_name,
    lora_family,
)
from engine.model_manager import ModelManager
from engine.pipelines.audio_to_video import AudioToVideoPipeline
from engine.pipelines.extend import ExtendPipeline
from engine.pipelines.ic_lora_video import IcLoraVideoPipeline
from engine.pipelines.image_to_video import ImageToVideoPipeline
from engine.pipelines.retake import RetakePipeline
from engine.pipelines.text_to_video import TextToVideoPipeline
from job_queue import JobQueue, Priority

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# --- Global state ---

model_manager = ModelManager()
model_download_manager = ModelDownloadManager()
t2v_pipeline = TextToVideoPipeline(model_manager)
i2v_pipeline = ImageToVideoPipeline(model_manager)
a2v_pipeline = AudioToVideoPipeline(model_manager)
iclora_pipeline = IcLoraVideoPipeline(model_manager)
retake_pipeline = RetakePipeline(model_manager)
extend_pipeline = ExtendPipeline(model_manager)
lora_manager = LoRAManager(model_manager)
# Video model picked by the user (HF repo ID or local pack directory), restored at startup.
# Read it through _current_video_model(), which checks that it is still on disk.
selected_video_model: str | None = None

# Job tracking: job_id -> {status, progress, result, error, job_type, prompt, priority}
jobs: dict[str, dict[str, Any]] = {}

# WebSocket connections per job
ws_connections: dict[str, list[WebSocket]] = {}

# Priority job queue — one GPU job at a time
job_queue = JobQueue()

# Active training runs: run_id -> (supervisor asyncio.Task, current subprocess|None).
# Used by the cancel endpoint to terminate the live subprocess and cancel the
# supervisor task (status-only cancellation is insufficient — the subprocess
# would keep running and hold the training lock).
_active_training: dict[str, tuple[Any, Any]] = {}


# --- Lifespan ---

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: load model stub, warm up, seed history, start queue. Shutdown: unload."""
    global selected_video_model
    log.info("Starting LTX Desktop backend...")
    models_folder.apply(models_folder.load())
    await asyncio.to_thread(model_download_manager.delete_interrupted_downloads)
    selected_video_model = model_selection.load()
    model_manager.load_model("default")  # Stub — actual model resolved at generation time
    aggressive_cleanup()
    # Populate history with existing video files not yet tracked
    seeded = history_store.seed_from_existing_files()
    if seeded:
        log.info("Seeded %d existing videos into history", seeded)
    # Start the job queue processor
    await job_queue.start()
    log.info("Backend ready")
    yield
    log.info("Shutting down...")
    await job_queue.stop()
    model_manager.unload_all()


app = FastAPI(
    title="LTX Desktop Backend",
    version="0.2.0",
    lifespan=lifespan,
)


# --- Request/Response models ---

class T2VRequest(BaseModel):
    """Text-to-Video generation request."""
    prompt: str = Field(..., min_length=1, max_length=2000)
    width: int = Field(default=768, ge=256, le=1920)
    height: int = Field(default=512, ge=256, le=1920)
    num_frames: int = Field(default=97, ge=9)
    steps: int = Field(default=8, ge=1, le=50)
    seed: int = Field(default=-1, description="Random seed (-1 for random)")
    guidance_scale: float = Field(default=3.0, ge=0.0, le=20.0)
    fps: int = Field(default=24, ge=1, le=60)
    pipeline_type: str = Field(
        default="distilled", pattern="^(distilled|one-stage|two-stage|two-stage-hq|dfr)$",
    )
    low_ram: bool = Field(default=False, description="Stream DiT blocks from disk (less RAM)")
    lora_ids: list[str] = Field(default=[], description="LoRA IDs to apply (empty = use active LoRAs)")
    # LTX-2.5 only (400 on 2.3 models)
    auto_duration: bool = Field(default=False, description="2.5 DurationHead picks the length")
    generated_keyframes: int = Field(default=0, ge=0, le=4, description="Keyframe slots")
    video_decoder: str = Field(default="conv", pattern="^(conv|diffusion)$")
    # Prompt Relay: local prompts gated to even slices of the timeline (global prompt still applies)
    segments: list[str] = Field(default=[], max_length=8)
    generate_audio: bool = Field(default=True, description="False = video only (skip audio decode)")
    # DFR (pipeline_type="dfr", LTX-2.5): spatial 2 = full-res epilogue;
    # temporal N = N x2 rounds (output fps = fps * 2**N)
    dfr_spatial_upscalings: int = Field(default=1, ge=1, le=2)
    dfr_temporal_upscalings: int = Field(default=0, ge=0, le=2)
    enable_teacache: bool = Field(default=False, description="~1.5x stage 1 on two-stage pipelines")
    negative_prompt: str | None = Field(
        default=None, max_length=2000, description="Steer away from this (CFG pipelines; None = lib default)",
    )


class I2VRequest(BaseModel):
    """Image-to-Video generation request."""
    prompt: str = Field(..., min_length=1, max_length=2000)
    source_image_path: str = Field(..., min_length=1)
    width: int = Field(default=768, ge=256, le=1920)
    height: int = Field(default=512, ge=256, le=1920)
    num_frames: int = Field(default=97, ge=9)
    steps: int = Field(default=8, ge=1, le=50)
    seed: int = Field(default=-1, description="Random seed (-1 for random)")
    guidance_scale: float = Field(default=3.0, ge=0.0, le=20.0)
    fps: int = Field(default=24, ge=1, le=60)
    pipeline_type: str = Field(
        default="distilled", pattern="^(distilled|one-stage|two-stage|two-stage-hq|dfr)$",
    )
    low_ram: bool = Field(default=False, description="Stream DiT blocks from disk (less RAM)")
    image_strength: float = Field(default=1.0, ge=0.0, le=1.0)
    lora_ids: list[str] = Field(default=[], description="LoRA IDs to apply (empty = use active LoRAs)")
    # LTX-2.5 only (400 on 2.3 models)
    auto_duration: bool = Field(default=False, description="2.5 DurationHead picks the length")
    generated_keyframes: int = Field(default=0, ge=0, le=4, description="Keyframe slots")
    video_decoder: str = Field(default="conv", pattern="^(conv|diffusion)$")
    # Prompt Relay: local prompts gated to even slices of the timeline (global prompt still applies)
    segments: list[str] = Field(default=[], max_length=8)
    generate_audio: bool = Field(default=True, description="False = video only (skip audio decode)")
    # DFR (pipeline_type="dfr", LTX-2.5): spatial 2 = full-res epilogue;
    # temporal N = N x2 rounds (output fps = fps * 2**N)
    dfr_spatial_upscalings: int = Field(default=1, ge=1, le=2)
    dfr_temporal_upscalings: int = Field(default=0, ge=0, le=2)
    enable_teacache: bool = Field(default=False, description="~1.5x stage 1 on two-stage pipelines")
    negative_prompt: str | None = Field(
        default=None, max_length=2000, description="Steer away from this (CFG pipelines; None = lib default)",
    )


class A2VRequest(BaseModel):
    """Audio-to-Video generation request.

    A2V always uses the library's two-stage Euler+CFG pipeline (beta), so it
    exposes no pipeline_type. ``steps`` is the stage-1 step count (default 30).
    """
    prompt: str = Field(..., min_length=1, max_length=2000)
    source_audio_path: str = Field(..., min_length=1)
    width: int = Field(default=768, ge=256, le=1920)
    height: int = Field(default=512, ge=256, le=1920)
    num_frames: int = Field(default=97, ge=9)
    steps: int = Field(default=30, ge=1, le=50)
    seed: int = Field(default=-1, description="Random seed (-1 for random)")
    guidance_scale: float = Field(default=3.0, ge=0.0, le=20.0)
    fps: int = Field(default=24, ge=1, le=60)
    audio_start: float = Field(default=0.0, ge=0.0, description="Audio start time in seconds")
    low_ram: bool = Field(default=False, description="Stream DiT blocks from disk (less RAM)")
    lora_ids: list[str] = Field(default=[], description="LoRA IDs to apply (empty = use active LoRAs)")
    negative_prompt: str | None = Field(
        default=None, max_length=2000, description="Steer away from this (CFG pipelines; None = lib default)",
    )


class ICLoraRequest(BaseModel):
    """IC-LoRA controlled generation request.

    IC-LoRA uses the library's two-stage pipeline, so it exposes no
    pipeline_type. ``steps`` is the stage-1 step count (default 30).
    """
    prompt: str = Field(..., min_length=1, max_length=2000)
    source_control_path: str = Field(..., min_length=1)
    extract_edges: bool = Field(default=False, description="Render canny edges from the source video")
    ic_lora_id: str | None = Field(default=None, description="IC-LoRA id of the catalog")
    ic_lora_path: str | None = Field(default=None, description="Explicit local path")
    ic_lora_strength: float = Field(default=1.0, ge=0.0, le=2.0)
    control_strength: float = Field(default=1.0, ge=0.0, le=1.0)
    conditioning_strength: float = Field(default=1.0, ge=0.0, le=1.0)
    width: int = Field(default=768, ge=256, le=1920)
    height: int = Field(default=512, ge=256, le=1920)
    num_frames: int = Field(default=97, ge=9)
    steps: int = Field(default=30, ge=1, le=50)
    seed: int = Field(default=-1, description="Random seed (-1 for random)")
    guidance_scale: float = Field(default=3.0, ge=0.0, le=20.0)
    fps: int = Field(default=24, ge=1, le=60)
    skip_stage_2: bool = Field(default=False)
    low_ram: bool = Field(default=False, description="Stream DiT blocks from disk (less RAM)")


class EnhanceRequest(BaseModel):
    """Prompt enhancement request."""
    prompt: str = Field(..., min_length=1, max_length=2000)
    is_i2v: bool = Field(default=False)


class EnhanceResponse(BaseModel):
    """Prompt enhancement response."""
    original: str
    enhanced: str


class RetakeRequest(BaseModel):
    """Retake (segment regeneration) request."""
    source_video_path: str = Field(..., min_length=1)
    prompt: str = Field(..., min_length=1, max_length=2000)
    start_time_s: float = Field(..., ge=0.0)
    end_time_s: float = Field(..., gt=0.0)
    steps: int = Field(default=8, ge=1, le=50)
    seed: int = Field(default=-1, description="Random seed (-1 for random)")
    fps: int = Field(default=24, ge=1, le=60)
    negative_prompt: str | None = Field(
        default=None, max_length=2000, description="Steer away from this (CFG pipelines; None = lib default)",
    )


class ExtendRequest(BaseModel):
    """Video extension request."""
    source_video_path: str = Field(..., min_length=1)
    prompt: str = Field(..., min_length=1, max_length=2000)
    direction: str = Field(default="forward", pattern="^(forward|backward)$")
    extension_frames: int = Field(default=49, ge=9)
    steps: int = Field(default=8, ge=1, le=50)
    seed: int = Field(default=-1, description="Random seed (-1 for random)")
    fps: int = Field(default=24, ge=1, le=60)
    negative_prompt: str | None = Field(
        default=None, max_length=2000, description="Steer away from this (CFG pipelines; None = lib default)",
    )


class QueueSubmitResponse(BaseModel):
    """Response after submitting a job to the queue."""
    job_id: str
    position: int
    queue_length: int


class JobResponse(BaseModel):
    """Response with a job ID."""
    job_id: str


class PriorityRequest(BaseModel):
    """Request to change a job's priority."""
    priority: str = Field(..., pattern="^(high|normal|low)$")


def _resolve_seed(seed: int) -> int:
    """Return a concrete seed — generates a random one if seed is -1."""
    if seed < 0:
        return random.randint(0, 2**31 - 1)
    return seed


def _resolve_lora_args(lora_ids: list[str]) -> list[str] | None:
    """Resolve LoRA IDs to path:strength strings for the generation subprocess.

    Args:
        lora_ids: List of LoRA ID slugs from the generation request.

    Returns:
        List of "path:strength" strings, or None if no LoRAs.
        The runner adds --lora flags itself.
    """
    if lora_ids:
        args: list[str] = []
        all_loras = {info.id: info for info in lora_manager.list_loras()}
        for lid in lora_ids:
            info = all_loras.get(lid)
            if info and info.compatible and info.path:
                # info.strength is the per-LoRA value set from the Generation
                # panel (persisted in LoRAManager), defaulting to 0.7.
                args.append(f"{info.path}:{info.strength}")
            else:
                log.warning("LoRA ID %r not found or incompatible — skipping", lid)
        return args or None

    # lora_ids is authoritative. An empty selection means "no LoRA for this
    # generation" — there is no global activation fallback. The Generation panel
    # is the single place to select and tune LoRAs.
    return None

class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    generation_count: int


class SystemInfoResponse(BaseModel):
    """System information response."""
    chip: str
    ram_total_gb: int
    ram_available_gb: float
    macos_version: str


class MemoryResponse(BaseModel):
    """Memory statistics response."""
    active_memory_gb: float
    cache_memory_gb: float
    peak_memory_gb: float
    system_available_gb: float
    generation_count_since_reload: int
    next_reload_in: int


class ResolutionLimit(BaseModel):
    """A resolution with its maximum recommended frames."""
    width: int
    height: int
    max_frames: int


class HardwareLimitsResponse(BaseModel):
    """Hardware-based generation limits (recommendations, not hard blocks)."""
    total_ram_gb: int
    max_resolution: ResolutionLimit
    resolution_limits: list[ResolutionLimit]
    warnings: list[str]


class LoRAInfoResponse(BaseModel):
    """LoRA metadata."""
    id: str
    name: str
    path: str
    lora_type: str
    compatible: bool
    loaded: bool
    size_mb: float
    strength: float = 0.7


class LoadLoRARequest(BaseModel):
    """Request to load a LoRA by ID with optional strength."""
    lora_id: str = Field(..., min_length=1)
    strength: float = Field(default=0.7, ge=0.0, le=1.0)


class UpdateLoRAStrengthRequest(BaseModel):
    """Request to update a LoRA's strength."""
    strength: float = Field(..., ge=0.0, le=1.0)


class ImportLoRARequest(BaseModel):
    """Request to import a LoRA from a file path."""
    source_path: str = Field(..., min_length=1)



class ExportVideoRequest(BaseModel):
    """Video re-encode/export request."""
    video_path: str = Field(..., min_length=1)
    codec: str = Field(default="h264", pattern="^(h264|h265|hevc|prores)$")
    output_format: str = Field(default="mp4", pattern="^(mp4|mov)$")
    bitrate: str = Field(default="8M")


class ExportFCPXMLRequest(BaseModel):
    """FCPXML export request for Final Cut Pro."""
    video_path: str = Field(..., min_length=1)
    clip_name: str = Field(default="LTX Generated Clip")
    frame_rate: str = Field(default="24/1")


class PathResponse(BaseModel):
    """Response carrying a single output file path."""
    output_path: str


class SuccessResponse(BaseModel):
    """Generic success/failure response."""
    success: bool
    message: str = ""


class TrainingPreflightRequest(BaseModel):
    """Request to run a training preflight memory check."""
    dataset_id: str = Field(..., min_length=1)
    low_ram: bool = Field(default=False)
    rank: int = Field(default=32, ge=1, le=128)


class TrainingRunRequest(BaseModel):
    """Request to start a LoRA training run."""
    dataset_id: str = Field(..., min_length=1)
    low_ram: bool = Field(default=False)
    rank: int = Field(default=32, ge=1, le=128)
    steps: int = Field(..., ge=1, le=10000)
    learning_rate: float | None = Field(default=None)
    seed: int | None = Field(default=None)


class TrainingRunResponse(BaseModel):
    """Response after starting a training run."""
    run_id: str
    job_id: str


# --- System endpoints ---

@app.get("/api/v1/system/health", response_model=HealthResponse)
async def health():
    """Health check endpoint."""
    stats = get_memory_stats()
    return HealthResponse(
        status="ok",
        model_loaded=model_manager.is_loaded(),
        generation_count=stats["generation_count_since_reload"],
    )


@app.get("/api/v1/system/info", response_model=SystemInfoResponse)
async def system_info():
    """Detect Apple Silicon chip and RAM."""
    chip = "Unknown"
    ram_total_gb = 0
    macos_version = platform.mac_ver()[0] or "Unknown"

    try:
        chip = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except Exception:
        pass

    try:
        ram_bytes = int(subprocess.run(
            ["sysctl", "-n", "hw.memsize"],
            capture_output=True, text=True, check=True,
        ).stdout.strip())
        ram_total_gb = ram_bytes // (1024**3)
    except Exception:
        pass

    stats = get_memory_stats()
    return SystemInfoResponse(
        chip=chip,
        ram_total_gb=ram_total_gb,
        ram_available_gb=stats["system_available_gb"],
        macos_version=macos_version,
    )


@app.get("/api/v1/system/memory", response_model=MemoryResponse)
async def memory_stats():
    """Real-time Metal memory statistics."""
    stats = get_memory_stats()
    return MemoryResponse(**stats)


@app.get("/api/v1/system/memory-pressure")
async def memory_pressure():
    """Check memory pressure and return current state with any actions taken."""
    result = memory_pressure_monitor.check_pressure(job_queue)
    return result


class MemoryPressureSettingsRequest(BaseModel):
    """Request to update memory pressure monitor settings."""
    auto_pause_enabled: bool | None = None
    auto_cleanup_enabled: bool | None = None


@app.post("/api/v1/system/memory-pressure/settings")
async def update_memory_pressure_settings(req: MemoryPressureSettingsRequest):
    """Toggle auto-pause and auto-cleanup settings."""
    if req.auto_pause_enabled is not None:
        memory_pressure_monitor.auto_pause_enabled = req.auto_pause_enabled
    if req.auto_cleanup_enabled is not None:
        memory_pressure_monitor.auto_cleanup_enabled = req.auto_cleanup_enabled
    return memory_pressure_monitor.get_state()


@app.post("/api/v1/system/memory-pressure/resume")
async def resume_memory_pressure_pause():
    """Manually resume a queue paused by memory pressure."""
    resumed = memory_pressure_monitor.manual_resume(job_queue)
    return {"resumed": resumed, **memory_pressure_monitor.get_state()}


class HFTokenRequest(BaseModel):
    """Request carrying a HuggingFace access token."""
    token: str = Field(..., min_length=1)


@app.get("/api/v1/system/hf-token")
async def hf_token_status():
    """Report whether a HuggingFace token is configured (for gated downloads).

    Returns ``configured`` and, when configured, the authenticated ``user``.
    Never returns the token itself.
    """
    from huggingface_hub import whoami

    try:
        info = whoami()
        return {"configured": True, "user": info.get("name")}
    except Exception:
        return {"configured": False, "user": None}


@app.post("/api/v1/system/hf-token")
async def set_hf_token(req: HFTokenRequest):
    """Store a HuggingFace token so gated IC-LoRA repos can be downloaded.

    Validates and persists the token via ``huggingface_hub.login`` (writes the
    standard HF token file, picked up automatically by all future downloads).
    The token is never logged.
    """
    from huggingface_hub import login, whoami

    try:
        login(token=req.token, add_to_git_credential=False)
    except Exception as e:
        # Don't interpolate the exception — HF error text can echo the token prefix.
        raise HTTPException(status_code=400, detail="Invalid or expired HuggingFace token.") from e
    try:
        info = whoami()
        user = info.get("name")
    except Exception:
        user = None
    log.info("HuggingFace token configured (user=%s)", user)
    return {"configured": True, "user": user}


@app.get("/api/v1/system/hardware-limits", response_model=HardwareLimitsResponse)
async def hardware_limits():
    """Return recommended resolution/frame limits based on detected RAM.

    These are recommendations, not hard blocks. Users can override them.
    """
    ram_total_gb = 0
    try:
        ram_bytes = int(subprocess.run(
            ["sysctl", "-n", "hw.memsize"],
            capture_output=True, text=True, check=True,
        ).stdout.strip())
        ram_total_gb = ram_bytes // (1024**3)
    except Exception:
        pass

    warnings: list[str] = []
    resolution_limits: list[ResolutionLimit] = []

    if ram_total_gb < 32:
        warnings.append(
            "Less than 32GB RAM detected — very limited capability. "
            "Expect slow generation and possible out-of-memory errors."
        )
        resolution_limits = [
            ResolutionLimit(width=384, height=256, max_frames=25),
            ResolutionLimit(width=256, height=384, max_frames=25),
        ]
        max_resolution = ResolutionLimit(width=384, height=256, max_frames=25)

    elif ram_total_gb < 48:
        # 32GB tier — tested and verified
        resolution_limits = [
            ResolutionLimit(width=384, height=256, max_frames=97),
            ResolutionLimit(width=256, height=384, max_frames=97),
            ResolutionLimit(width=768, height=512, max_frames=97),
            ResolutionLimit(width=512, height=768, max_frames=97),
            ResolutionLimit(width=1280, height=704, max_frames=49),
            ResolutionLimit(width=704, height=1280, max_frames=49),
        ]
        max_resolution = ResolutionLimit(width=1280, height=704, max_frames=49)

    elif ram_total_gb < 64:
        # 48GB tier
        resolution_limits = [
            ResolutionLimit(width=384, height=256, max_frames=97),
            ResolutionLimit(width=256, height=384, max_frames=97),
            ResolutionLimit(width=768, height=512, max_frames=97),
            ResolutionLimit(width=512, height=768, max_frames=97),
            ResolutionLimit(width=1280, height=704, max_frames=97),
            ResolutionLimit(width=704, height=1280, max_frames=97),
        ]
        max_resolution = ResolutionLimit(width=1280, height=704, max_frames=97)

    else:
        # 64GB+ tier — Full HD should fit
        resolution_limits = [
            ResolutionLimit(width=384, height=256, max_frames=97),
            ResolutionLimit(width=256, height=384, max_frames=97),
            ResolutionLimit(width=768, height=512, max_frames=97),
            ResolutionLimit(width=512, height=768, max_frames=97),
            ResolutionLimit(width=1280, height=704, max_frames=97),
            ResolutionLimit(width=704, height=1280, max_frames=97),
            ResolutionLimit(width=1920, height=1080, max_frames=97),
            ResolutionLimit(width=1080, height=1920, max_frames=97),
        ]
        max_resolution = ResolutionLimit(width=1920, height=1080, max_frames=97)

    return HardwareLimitsResponse(
        total_ram_gb=ram_total_gb,
        max_resolution=max_resolution,
        resolution_limits=resolution_limits,
        warnings=warnings,
    )


# --- Model management endpoints ---


class ModelInfoResponse(BaseModel):
    """Information about a single model."""

    id: str
    name: str
    description: str
    size_gb: float
    model_type: str
    downloaded: bool
    hf_repo: str
    source: str = "hf"  # "hf" (catalog, HF cache) or "local" (registered pack directory)
    gated: bool = False
    family: str | None = None  # "2.3" / "2.5" for video generators and IC-LoRAs
    capabilities: dict[str, bool] | None = None


class ModelListResponse(BaseModel):
    """List of models with total disk usage and selected model."""

    models: list[ModelInfoResponse]
    total_disk_gb: float
    selected_video_model: str | None = None
    models_folder: str
    models_folder_available: bool  # False: its drive is not connected
    models_folder_is_default: bool


class ModelDownloadRequest(BaseModel):
    """Request to download a model."""

    model_id: str = Field(..., min_length=1)


class ModelDownloadResponse(BaseModel):
    """Response with download tracking ID."""

    download_id: str
    model_id: str


class DownloadStatusResponse(BaseModel):
    """Download progress status."""

    download_id: str
    model_id: str
    status: str  # pending, downloading, completed, failed
    progress: float  # 0.0 to 1.0
    downloaded_bytes: int  # files that were already there included
    total_bytes: int | None = None  # null until the sizes are known
    speed_bytes_per_s: float = 0.0
    eta_s: int | None = None  # only while the speed is steady
    stalled_s: int | None = None  # seconds without any data, null when data arrives
    waiting: bool = False  # no data here, but another download receives some
    error: str | None = None


class ModelDeleteResponse(BaseModel):
    """Response after deleting a model."""

    success: bool
    model_id: str
    freed_gb: float
    message: str


@app.get("/api/v1/models", response_model=ModelListResponse)
async def list_models():
    """List all known models with download status, size, and selected model."""
    models = model_download_manager.list_models()
    return ModelListResponse(
        models=[ModelInfoResponse(**m) for m in models],
        total_disk_gb=round(model_download_manager.total_disk_gb(), 2),
        selected_video_model=_current_video_model(),
        models_folder=str(models_folder.current()),
        models_folder_available=models_folder.is_available(),
        models_folder_is_default=models_folder.current() == models_folder.DEFAULT,
    )


class ModelsFolderRequest(BaseModel):
    """Folder that holds the models; null for the default HuggingFace cache."""

    path: str | None = Field(default=None, min_length=1)


@app.put("/api/v1/models/folder")
async def set_models_folder(req: ModelsFolderRequest):
    """Store and look for models in another folder. Models already downloaded are not moved."""
    _check_training_lock()
    if model_download_manager.downloading_ids():
        raise HTTPException(status_code=409, detail="Wait for the current download to finish.")
    try:
        models_folder.choose(req.path)
    except (ValueError, OSError) as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    log.info("Models folder: %s", models_folder.current())
    return {"success": True, "models_folder": str(models_folder.current())}


def _check_models_folder() -> None:
    """409 when the chosen folder is missing, before anything is downloaded."""
    if not models_folder.is_available():
        raise HTTPException(status_code=409, detail=(
            f"The models folder {models_folder.current()} is not available. Reconnect its drive, "
            "or choose another folder in Settings > Models."
        ))


class ModelSelectRequest(BaseModel):
    """Request to select a video generation model."""
    model_id: str = Field(..., min_length=1)


@app.post("/api/v1/models/select")
async def select_model(req: ModelSelectRequest):
    """Select which video generation model to use for generation."""
    global selected_video_model
    model = model_download_manager.get_model(req.model_id)
    if model is None:
        raise HTTPException(status_code=404, detail=f"Unknown model: {req.model_id}")
    if model["model_type"] != "video_generator":
        raise HTTPException(status_code=400, detail="Can only select video generator models")
    if not model["downloaded"]:
        raise HTTPException(status_code=400, detail=f"Model not downloaded: {req.model_id}")

    # Look up the HF repo for this model ID
    for m in model_download_manager.list_models():
        if m["id"] == req.model_id:
            selected_video_model = m["hf_repo"]
            model_selection.save(selected_video_model)
            break

    log.info("Selected video model: %s (%s)", req.model_id, selected_video_model)
    return {"success": True, "model_id": req.model_id, "hf_repo": selected_video_model}


class LocalModelRequest(BaseModel):
    """Register a local model pack directory."""
    path: str = Field(..., min_length=1)
    name: str | None = Field(default=None, max_length=100)


@app.post("/api/v1/models/local", response_model=ModelInfoResponse)
async def register_local_model(req: LocalModelRequest):
    """Register a local LTX pack directory (e.g. a converted or pre-downloaded 2.5 pack)."""
    try:
        entry = local_models.register(req.path, req.name)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    model = model_download_manager.get_model(entry["id"])
    return ModelInfoResponse(**model)


@app.delete("/api/v1/models/local/{model_id}")
async def unregister_local_model(model_id: str):
    """Unregister a local pack. Its files are left untouched."""
    global selected_video_model
    entry = next((e for e in local_models.list_local() if e["id"] == model_id), None)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Unknown local model: {model_id}")
    local_models.unregister(model_id)
    if selected_video_model == entry["path"]:
        selected_video_model = None
        model_selection.save(None)
    return {"success": True, "model_id": model_id}


@app.post("/api/v1/models/download", response_model=ModelDownloadResponse)
async def download_model(req: ModelDownloadRequest):
    """Start downloading a model asynchronously."""
    model = model_download_manager.get_model(req.model_id)
    if model is None:
        raise HTTPException(status_code=404, detail=f"Unknown model: {req.model_id}")
    if model["downloaded"]:
        raise HTTPException(
            status_code=400, detail=f"Model already downloaded: {req.model_id}"
        )
    _check_models_folder()

    download_id = str(uuid.uuid4())[:8]
    model_download_manager.start_download(download_id, req.model_id)

    asyncio.create_task(_run_download(download_id, req.model_id))

    return ModelDownloadResponse(download_id=download_id, model_id=req.model_id)


async def _run_download(download_id: str, model_id: str) -> None:
    """Execute model download in background thread."""
    try:
        await asyncio.get_event_loop().run_in_executor(
            None, model_download_manager.download_model, download_id, model_id
        )
    except Exception as e:
        log.error("Download %s failed: %s", download_id, e)
        model_download_manager.fail_download(download_id, str(e))


@app.get(
    "/api/v1/models/download/{download_id}/status",
    response_model=DownloadStatusResponse,
)
async def download_status(download_id: str):
    """Check download progress."""
    status = model_download_manager.get_download_status(download_id)
    if status is None:
        raise HTTPException(
            status_code=404, detail=f"Unknown download: {download_id}"
        )
    return DownloadStatusResponse(**status)


@app.delete("/api/v1/models/{model_id}", response_model=ModelDeleteResponse)
async def delete_model(model_id: str):
    """Delete a downloaded model to free disk space."""
    model = model_download_manager.get_model(model_id)
    if model is None:
        raise HTTPException(status_code=404, detail=f"Unknown model: {model_id}")
    if model["source"] == "local":
        raise HTTPException(
            status_code=400,
            detail="Local packs are never deleted from disk; unregister them instead",
        )
    if model["model_type"] == "extra":
        raise HTTPException(status_code=400, detail="Delete the model to remove all its files")
    if not model["downloaded"]:
        raise HTTPException(
            status_code=400, detail=f"Model not downloaded: {model_id}"
        )

    freed = await asyncio.get_event_loop().run_in_executor(
        None, model_download_manager.delete_model, model_id
    )
    return ModelDeleteResponse(
        success=True,
        model_id=model_id,
        freed_gb=round(freed, 2),
        message=f"Deleted {model_id}, freed {freed:.2f} GB",
    )


# --- Helper: map priority string to enum ---

_PRIORITY_MAP: dict[str, Priority] = {
    "high": Priority.HIGH,
    "normal": Priority.NORMAL,
    "low": Priority.LOW,
}


# --- Generation endpoints ---


def _check_queue_paused() -> None:
    """Check if the queue is paused by memory pressure and reject new jobs.

    Also triggers a memory pressure check before accepting the job.
    """
    memory_pressure_monitor.check_pressure(job_queue)
    if job_queue.is_paused:
        raise HTTPException(
            status_code=503,
            detail="Queue is paused due to memory pressure. Wait for memory to recover or manually resume.",
        )


def _check_training_lock() -> None:
    """Raise 409 if training is in progress."""
    from training_lock import training_lock as _tl
    if _tl.is_held():
        raise HTTPException(status_code=409, detail="Training in progress")


# LTX-2.5 transformers are ~19 GB at q8: below this much RAM, force block streaming
_LTX25_FULL_RAM_GB = 64


def _current_video_model() -> str | None:
    """The user's model if it is on disk, else one that is (the default first), else None.

    The user's choice is kept, so a pack on an external drive is used again once the drive is back.
    A model still being downloaded is skipped: its transformer can be there before the other files.
    """
    candidates = [
        selected_video_model, DEFAULT_MODEL_REPO, *model_download_manager.video_model_repos(),
    ]
    incomplete = model_download_manager.downloading_repos()
    return next(
        (r for r in candidates if r and r not in incomplete and is_model_on_disk(r)), None
    )


def _require_models(
    mode: str = "", *, low_ram: bool = False, video: bool = True, ic_lora: str | None = None
) -> None:
    """428 listing the models a request needs and that are not on this Mac.

    The library downloads what it misses, without asking, and always the whole repo. The app shows
    this list with its size, and starts the downloads only if the user agrees.

    Args:
        mode: Pipeline type or kind of run, see ``model_files.parts_for``.
        low_ram: Some modes need fewer files with block streaming.
        video: False for prompt enhancement, which only runs the text encoder.
        ic_lora: Catalog ID of the IC-LoRA the run applies.
    """
    downloading = model_download_manager.downloading_ids()
    models = model_download_manager.list_models(measure=False)
    missing = []
    if video:
        videos = [m for m in models if m["model_type"] == "video_generator"]
        current = _current_video_model()
        repo = model_files.repo_of(current) if current else None
        if current is None:
            missing.append(next(
                (m for m in videos if m["id"] in downloading),
                next(m for m in videos if m["hf_repo"] == DEFAULT_MODEL_REPO),
            ))
            repo = missing[0]["hf_repo"]
        parts = model_files.parts_for(mode, low_ram=low_ram)
        if repo is None:
            _check_local_pack(current, parts)
        else:
            base = next(m for m in videos if m["hf_repo"] == repo and m["source"] == "hf")
            extras = [model_download_manager.get_model(f"{base['id']}:{part}") for part in parts]
            missing += [m for m in extras if not m["downloaded"]]
    if not video or _selected_family() == FAMILY_23:
        encoder = next(m for m in models if m["id"] == TEXT_ENCODER_ID)
        if not encoder["downloaded"] or encoder["id"] in downloading:
            missing.append(encoder)
    if ic_lora:
        lora = next(m for m in models if m["id"] == ic_lora)
        if not lora["downloaded"] or ic_lora in downloading:
            missing.append(lora)
    if not missing:
        return
    _check_models_folder()

    names = " and ".join(m["name"] for m in missing)
    if all(m["id"] in downloading for m in missing):
        message = f"Still downloading {names}. Try again when it is finished."
    else:
        total = sum(m["size_gb"] for m in missing if m["id"] not in downloading)
        message = f"Not on this Mac yet: {names} ({total:.1f} GB)."
        if not any(m["model_type"] == "extra" for m in missing):  # those are not in the list
            message += " Download in Settings > Models."
    raise HTTPException(status_code=428, detail={
        "code": "models_missing",
        "message": message,
        "free_gb": free_disk_gb(),
        "models": [
            {
                "id": m["id"], "name": m["name"], "size_gb": m["size_gb"],
                "model_type": m["model_type"], "downloading": m["id"] in downloading,
            }
            for m in missing
        ],
    })


def _check_local_pack(path: str, parts: tuple[str, ...]) -> None:
    """400 when a local pack lacks files for this mode: the app cannot download into it."""
    folder = Path(get_model_repo(path)[0])
    family = detect_family(folder)
    names = [name for part in parts for name in model_files.missing_in_pack(folder, family, part)]
    if names:
        raise HTTPException(status_code=400, detail=(
            f"This mode needs {' and '.join(names)}, missing from {folder}. Add the files there, or "
            "use the Distilled pipeline or another model."
        ))


def _selected_family() -> str:
    """Model family ("2.3"/"2.5") of the currently selected video model."""
    path, _ = get_model_repo(_current_video_model())
    if Path(path).is_dir():
        return detect_family(path)
    return family_from_repo_name(path)


def _require_capability(feature: str, label: str) -> None:
    """400 if the selected model's family lacks ``feature``."""
    family = _selected_family()
    if not capabilities(family)[feature]:
        raise HTTPException(
            status_code=400,
            detail=f"{label} is not available for LTX-{family} models. Select an LTX-2.3 model.",
        )


def _force_low_ram(req: T2VRequest | I2VRequest | ICLoraRequest, family: str) -> None:
    """Turn block streaming on for LTX-2.5 on Macs that cannot hold its transformer."""
    if family == FAMILY_25 and not req.low_ram and _system_ram_gb() < _LTX25_FULL_RAM_GB:
        log.info("LTX-2.5 on < %d GB RAM: forcing low-RAM block streaming", _LTX25_FULL_RAM_GB)
        req.low_ram = True


def _ic_lora_error(req: ICLoraRequest) -> str | None:
    """Why the selected model cannot run the IC-LoRA of a request, or None if it can."""
    family = _selected_family()
    if req.ic_lora_path:
        # The library takes a path that does not exist for a repo ID, and downloads it
        if not Path(req.ic_lora_path).is_file():
            return f"IC-LoRA file not found: {req.ic_lora_path}"
        name, made_for = Path(req.ic_lora_path).name, lora_family(req.ic_lora_path)
    else:
        lora = model_download_manager.get_model(req.ic_lora_id or DEFAULT_IC_LORA_ID)
        if lora is None or lora["model_type"] != "ic-lora":
            return f"Unknown IC-LoRA: {req.ic_lora_id}"
        name, made_for = lora["name"], lora["family"]
    if made_for and made_for != family:
        return (
            f"{name} was made for LTX-{made_for}, and the selected model is LTX-{family}. "
            f"Choose an IC-LoRA made for LTX-{family}, or select an LTX-{made_for} model."
        )
    return None


def _apply_family_rules(req: T2VRequest | I2VRequest) -> None:
    """Validate 2.5-only options against the selected model; force low-RAM for 2.5 on small Macs."""
    family = _selected_family()
    caps = capabilities(family)
    if req.lora_ids and not caps["loras"]:
        raise HTTPException(
            status_code=400,
            detail=f"LoRAs in the library target LTX-2.3 and cannot be applied to LTX-{family}",
        )
    if req.auto_duration and not caps["auto_duration"]:
        raise HTTPException(status_code=400, detail="Auto duration requires an LTX-2.5 model")
    if req.generated_keyframes and not caps["generated_keyframes"]:
        raise HTTPException(status_code=400, detail="Keyframe slots require an LTX-2.5 model")
    if req.pipeline_type == "dfr":
        if not caps["dfr"]:
            raise HTTPException(status_code=400, detail="DFR requires an LTX-2.5 model")
        if req.generated_keyframes:
            raise HTTPException(status_code=400, detail="DFR places its own keyframe slots")
        if req.segments and (req.dfr_temporal_upscalings or req.dfr_spatial_upscalings == 2):
            raise HTTPException(status_code=400, detail="Shots don't work with DFR upscaling rounds")
    if req.negative_prompt is not None and req.pipeline_type in ("distilled", "dfr"):
        raise HTTPException(
            status_code=400, detail="Negative prompts need a CFG pipeline (one-stage, two-stage or HQ)",
        )
    if any(not s.strip() for s in req.segments):
        raise HTTPException(status_code=400, detail="Prompt Relay segments must not be empty")
    if req.enable_teacache:
        if req.pipeline_type not in ("two-stage", "two-stage-hq"):
            raise HTTPException(status_code=400, detail="TeaCache needs a two-stage pipeline")
        if not caps["teacache"]:
            raise HTTPException(status_code=400, detail=f"TeaCache is not available for LTX-{family}")
    if req.video_decoder != "conv" and not caps["diffusion_decoder"]:
        raise HTTPException(status_code=400, detail="Diffusion decoder requires an LTX-2.5 model")
    _force_low_ram(req, family)


@app.post("/api/v1/generate/text-to-video", response_model=QueueSubmitResponse)
async def generate_t2v(req: T2VRequest, priority: str = "normal"):
    """Submit a text-to-video generation job to the queue.

    Args:
        req: Generation parameters.
        priority: Job priority (high, normal, low). Default: normal.
    """
    _check_queue_paused()
    _check_training_lock()
    _apply_family_rules(req)
    _require_models(req.pipeline_type, low_ram=req.low_ram)
    job_id = str(uuid.uuid4())[:8]
    pri = _PRIORITY_MAP.get(priority, Priority.NORMAL)
    jobs[job_id] = {
        "status": "queued", "progress": 0.0, "result": None, "error": None,
        "job_type": "t2v", "prompt": req.prompt, "priority": priority,
    }

    position = await job_queue.submit(
        job_id=job_id,
        job_type="t2v",
        priority=pri,
        prompt=req.prompt,
        coroutine_factory=lambda jid=job_id, r=req: _run_t2v(jid, r),
    )

    return QueueSubmitResponse(
        job_id=job_id, position=position, queue_length=job_queue.get_queue_length(),
    )



@app.post("/api/v1/generate/image-to-video", response_model=QueueSubmitResponse)
async def generate_i2v(req: I2VRequest, priority: str = "normal"):
    """Submit an image-to-video generation job to the queue.

    Args:
        req: Generation parameters.
        priority: Job priority (high, normal, low). Default: normal.
    """
    _check_queue_paused()
    _check_training_lock()
    _apply_family_rules(req)
    _require_models(req.pipeline_type, low_ram=req.low_ram)
    job_id = str(uuid.uuid4())[:8]
    pri = _PRIORITY_MAP.get(priority, Priority.NORMAL)
    jobs[job_id] = {
        "status": "queued", "progress": 0.0, "result": None, "error": None,
        "job_type": "i2v", "prompt": req.prompt, "priority": priority,
    }

    position = await job_queue.submit(
        job_id=job_id,
        job_type="i2v",
        priority=pri,
        prompt=req.prompt,
        coroutine_factory=lambda jid=job_id, r=req: _run_i2v(jid, r),
    )

    return QueueSubmitResponse(
        job_id=job_id, position=position, queue_length=job_queue.get_queue_length(),
    )


def _output_fps(req: T2VRequest | I2VRequest) -> int:
    """DFR temporal rounds double the frame rate per round."""
    if req.pipeline_type == "dfr":
        return req.fps * 2 ** req.dfr_temporal_upscalings
    return req.fps


def _history_frames(output_path: str, req: T2VRequest | I2VRequest) -> int:
    """Frame count for history; auto-duration clips are probed since the model picked the length."""
    if not req.auto_duration and not (req.pipeline_type == "dfr" and req.dfr_temporal_upscalings):
        return req.num_frames
    try:
        from engine.ffmpeg_utils import probe_video_info
        _, _, duration = probe_video_info(output_path)
        return round(duration * _output_fps(req))
    except Exception:
        return req.num_frames


async def _run_t2v(job_id: str, req: T2VRequest) -> None:
    """Execute T2V generation in background."""
    jobs[job_id]["status"] = "running"
    resolved_seed = _resolve_seed(req.seed)

    async def progress_cb(step: int, total: int, pct: float, preview_frame: str | None = None, *, status: str | None = None) -> None:
        jobs[job_id]["progress"] = pct
        await _broadcast_progress(job_id, step, total, pct, preview_frame=preview_frame, status=status)

    try:
        result = await t2v_pipeline.generate(
            prompt=req.prompt,
            width=req.width,
            height=req.height,
            num_frames=req.num_frames,
            steps=req.steps,
            seed=resolved_seed,
            guidance_scale=req.guidance_scale,
            fps=req.fps,
            pipeline_type=req.pipeline_type,
            low_ram=req.low_ram,
            lora_args=_resolve_lora_args(req.lora_ids),
            model_repo_id=_current_video_model(),
            negative_prompt=req.negative_prompt,
            dfr_spatial_upscalings=req.dfr_spatial_upscalings,
            dfr_temporal_upscalings=req.dfr_temporal_upscalings,
            auto_duration=req.auto_duration,
            generated_keyframes=req.generated_keyframes,
            video_decoder=req.video_decoder,
            segments=req.segments,
            generate_audio=req.generate_audio,
            enable_teacache=req.enable_teacache,
            progress_callback=progress_cb,
        )
        jobs[job_id]["status"] = "completed"
        jobs[job_id]["progress"] = 1.0
        jobs[job_id]["result"] = {
            "job_id": result.job_id,
            "output_path": result.output_path,
            "duration_seconds": result.duration_seconds,
            "memory_after": result.memory_after,
            "stages": result.stages,
        }
        await _broadcast_progress(job_id, 0, 0, 1.0, done=True)
        log.info("Job %s completed in %.2fs", job_id, result.duration_seconds)

        history_store.add_entry(
            job_id=job_id,
            prompt=req.prompt,
            output_path=result.output_path,
            duration_seconds=result.duration_seconds,
            width=req.width,
            height=req.height,
            num_frames=_history_frames(result.output_path, req),
            fps=_output_fps(req),
            seed=resolved_seed,
            generation_type="t2v",
        )

    except Exception as e:
        jobs[job_id]["status"] = "failed"
        jobs[job_id]["error"] = str(e)
        log.error("Job %s failed: %s", job_id, e)
        await _broadcast_progress(job_id, 0, 0, 0.0, error=str(e))
    finally:
        memory_pressure_monitor.check_pressure(job_queue)





async def _run_i2v(job_id: str, req: I2VRequest) -> None:
    """Execute I2V generation in background."""
    jobs[job_id]["status"] = "running"
    resolved_seed = _resolve_seed(req.seed)

    async def progress_cb(step: int, total: int, pct: float, preview_frame: str | None = None, *, status: str | None = None) -> None:
        jobs[job_id]["progress"] = pct
        await _broadcast_progress(job_id, step, total, pct, preview_frame=preview_frame, status=status)

    try:
        result = await i2v_pipeline.generate(
            prompt=req.prompt,
            source_image_path=req.source_image_path,
            width=req.width,
            height=req.height,
            num_frames=req.num_frames,
            steps=req.steps,
            seed=resolved_seed,
            guidance_scale=req.guidance_scale,
            fps=req.fps,
            pipeline_type=req.pipeline_type,
            low_ram=req.low_ram,
            image_strength=req.image_strength,
            lora_args=_resolve_lora_args(req.lora_ids),
            model_repo_id=_current_video_model(),
            negative_prompt=req.negative_prompt,
            dfr_spatial_upscalings=req.dfr_spatial_upscalings,
            dfr_temporal_upscalings=req.dfr_temporal_upscalings,
            auto_duration=req.auto_duration,
            generated_keyframes=req.generated_keyframes,
            video_decoder=req.video_decoder,
            segments=req.segments,
            generate_audio=req.generate_audio,
            enable_teacache=req.enable_teacache,
            progress_callback=progress_cb,
        )
        jobs[job_id]["status"] = "completed"
        jobs[job_id]["progress"] = 1.0
        jobs[job_id]["result"] = {
            "job_id": result.job_id,
            "output_path": result.output_path,
            "duration_seconds": result.duration_seconds,
            "memory_after": result.memory_after,
            "stages": result.stages,
        }
        await _broadcast_progress(job_id, 0, 0, 1.0, done=True)
        log.info("I2V %s completed in %.2fs", job_id, result.duration_seconds)

        history_store.add_entry(
            job_id=job_id,
            prompt=req.prompt,
            output_path=result.output_path,
            duration_seconds=result.duration_seconds,
            width=req.width,
            height=req.height,
            num_frames=_history_frames(result.output_path, req),
            fps=_output_fps(req),
            seed=resolved_seed,
            generation_type="i2v",
        )

    except Exception as e:
        jobs[job_id]["status"] = "failed"
        jobs[job_id]["error"] = str(e)
        log.error("I2V %s failed: %s", job_id, e)
        await _broadcast_progress(job_id, 0, 0, 0.0, error=str(e))
    finally:
        memory_pressure_monitor.check_pressure(job_queue)


@app.post("/api/v1/generate/audio-to-video", response_model=QueueSubmitResponse)
async def generate_a2v(req: A2VRequest, priority: str = "normal"):
    """Submit an audio-to-video generation job to the queue.

    Args:
        req: Generation parameters.
        priority: Job priority (high, normal, low). Default: normal.
    """
    _check_queue_paused()
    _check_training_lock()
    _require_models("a2v", low_ram=req.low_ram)
    job_id = str(uuid.uuid4())[:8]
    pri = _PRIORITY_MAP.get(priority, Priority.NORMAL)
    jobs[job_id] = {
        "status": "queued", "progress": 0.0, "result": None, "error": None,
        "job_type": "a2v", "prompt": req.prompt, "priority": priority,
    }

    position = await job_queue.submit(
        job_id=job_id,
        job_type="a2v",
        priority=pri,
        prompt=req.prompt,
        coroutine_factory=lambda jid=job_id, r=req: _run_a2v(jid, r),
    )

    return QueueSubmitResponse(
        job_id=job_id, position=position, queue_length=job_queue.get_queue_length(),
    )


async def _run_a2v(job_id: str, req: A2VRequest) -> None:
    """Execute A2V generation in background."""
    jobs[job_id]["status"] = "running"
    resolved_seed = _resolve_seed(req.seed)

    async def progress_cb(step: int, total: int, pct: float, preview_frame: str | None = None, *, status: str | None = None) -> None:
        jobs[job_id]["progress"] = pct
        await _broadcast_progress(job_id, step, total, pct, preview_frame=preview_frame, status=status)

    try:
        result = await a2v_pipeline.generate(
            prompt=req.prompt,
            source_audio_path=req.source_audio_path,
            width=req.width,
            height=req.height,
            num_frames=req.num_frames,
            steps=req.steps,
            seed=resolved_seed,
            guidance_scale=req.guidance_scale,
            fps=req.fps,
            audio_start=req.audio_start,
            low_ram=req.low_ram,
            lora_args=_resolve_lora_args(req.lora_ids),
            model_repo_id=_current_video_model(),
            negative_prompt=req.negative_prompt,
            progress_callback=progress_cb,
        )
        jobs[job_id]["status"] = "completed"
        jobs[job_id]["progress"] = 1.0
        jobs[job_id]["result"] = {
            "job_id": result.job_id,
            "output_path": result.output_path,
            "duration_seconds": result.duration_seconds,
            "memory_after": result.memory_after,
            "stages": result.stages,
        }
        await _broadcast_progress(job_id, 0, 0, 1.0, done=True)
        log.info("A2V %s completed in %.2fs", job_id, result.duration_seconds)

        history_store.add_entry(
            job_id=job_id,
            prompt=req.prompt,
            output_path=result.output_path,
            duration_seconds=result.duration_seconds,
            width=req.width,
            height=req.height,
            num_frames=req.num_frames,
            fps=req.fps,
            seed=resolved_seed,
            generation_type="a2v",
        )

    except Exception as e:
        jobs[job_id]["status"] = "failed"
        jobs[job_id]["error"] = str(e)
        log.error("A2V %s failed: %s", job_id, e)
        await _broadcast_progress(job_id, 0, 0, 0.0, error=str(e))
    finally:
        memory_pressure_monitor.check_pressure(job_queue)


@app.post("/api/v1/generate/ic-lora", response_model=QueueSubmitResponse)
async def generate_ic_lora(req: ICLoraRequest, priority: str = "normal"):
    """Submit an IC-LoRA controlled generation job to the queue."""
    _check_queue_paused()
    _check_training_lock()
    if error := _ic_lora_error(req):
        raise HTTPException(status_code=400, detail=error)
    _force_low_ram(req, _selected_family())
    ic_lora = None if req.ic_lora_path else req.ic_lora_id or DEFAULT_IC_LORA_ID
    _require_models("ic-lora", low_ram=req.low_ram, ic_lora=ic_lora)
    job_id = str(uuid.uuid4())[:8]
    pri = _PRIORITY_MAP.get(priority, Priority.NORMAL)
    jobs[job_id] = {
        "status": "queued", "progress": 0.0, "result": None, "error": None,
        "job_type": "ic-lora", "prompt": req.prompt, "priority": priority,
    }
    position = await job_queue.submit(
        job_id=job_id, job_type="ic-lora", priority=pri, prompt=req.prompt,
        coroutine_factory=lambda jid=job_id, r=req: _run_ic_lora(jid, r),
    )
    return QueueSubmitResponse(
        job_id=job_id, position=position, queue_length=job_queue.get_queue_length(),
    )


async def _run_ic_lora(job_id: str, req: ICLoraRequest) -> None:
    """Execute IC-LoRA generation in background."""
    jobs[job_id]["status"] = "running"
    resolved_seed = _resolve_seed(req.seed)

    # Checked again: the model can be changed, or the IC-LoRA deleted, while the job waits
    lora_path = req.ic_lora_path or resolve_ic_lora_path(req.ic_lora_id)
    msg = _ic_lora_error(req)
    if not msg and not lora_path:
        msg = "The IC-LoRA is not on this Mac anymore. Download it in Settings > Models."
    if msg:
        jobs[job_id]["status"] = "failed"
        jobs[job_id]["error"] = msg
        await _broadcast_progress(job_id, 0, 0, 0.0, error=msg)
        return

    async def progress_cb(step, total, pct, preview_frame=None, *, status=None):
        jobs[job_id]["progress"] = pct
        await _broadcast_progress(job_id, step, total, pct, preview_frame=preview_frame, status=status)

    try:
        result = await iclora_pipeline.generate(
            prompt=req.prompt,
            source_control_path=req.source_control_path,
            ic_lora_path=lora_path,
            extract_edges_first=req.extract_edges,
            width=req.width, height=req.height, num_frames=req.num_frames,
            steps=req.steps, seed=resolved_seed, guidance_scale=req.guidance_scale,
            fps=req.fps, control_strength=req.control_strength,
            ic_lora_strength=req.ic_lora_strength,
            conditioning_strength=req.conditioning_strength,
            skip_stage_2=req.skip_stage_2, low_ram=req.low_ram,
            model_repo_id=_current_video_model(), progress_callback=progress_cb,
        )
        jobs[job_id]["status"] = "completed"
        jobs[job_id]["progress"] = 1.0
        jobs[job_id]["result"] = {
            "job_id": result.job_id, "output_path": result.output_path,
            "duration_seconds": result.duration_seconds,
            "memory_after": result.memory_after, "stages": result.stages,
        }
        await _broadcast_progress(job_id, 0, 0, 1.0, done=True)
        log.info("IC-LoRA %s completed in %.2fs", job_id, result.duration_seconds)
        history_store.add_entry(
            job_id=job_id, prompt=req.prompt, output_path=result.output_path,
            duration_seconds=result.duration_seconds, width=req.width,
            height=req.height, num_frames=req.num_frames, fps=req.fps,
            seed=resolved_seed, generation_type="ic-lora",
        )
    except Exception as e:
        jobs[job_id]["status"] = "failed"
        jobs[job_id]["error"] = str(e)
        log.error("IC-LoRA %s failed: %s", job_id, e)
        await _broadcast_progress(job_id, 0, 0, 0.0, error=str(e))
    finally:
        memory_pressure_monitor.check_pressure(job_queue)


@app.post("/api/v1/generate/retake", response_model=QueueSubmitResponse)
async def generate_retake(req: RetakeRequest, priority: str = "normal"):
    """Submit a retake (segment regeneration) job to the queue."""
    _check_training_lock()
    _require_models("retake")
    job_id = str(uuid.uuid4())[:8]
    pri = _PRIORITY_MAP.get(priority, Priority.NORMAL)
    jobs[job_id] = {
        "status": "queued", "progress": 0.0, "result": None, "error": None,
        "job_type": "retake", "prompt": req.prompt, "priority": priority,
    }

    position = await job_queue.submit(
        job_id=job_id,
        job_type="retake",
        priority=pri,
        prompt=req.prompt,
        coroutine_factory=lambda jid=job_id, r=req: _run_retake(jid, r),
    )

    return QueueSubmitResponse(
        job_id=job_id, position=position, queue_length=job_queue.get_queue_length(),
    )


@app.post("/api/v1/generate/extend", response_model=QueueSubmitResponse)
async def generate_extend(req: ExtendRequest, priority: str = "normal"):
    """Submit a video extension job to the queue."""
    _check_training_lock()
    _require_models("extend")
    job_id = str(uuid.uuid4())[:8]
    pri = _PRIORITY_MAP.get(priority, Priority.NORMAL)
    jobs[job_id] = {
        "status": "queued", "progress": 0.0, "result": None, "error": None,
        "job_type": "extend", "prompt": req.prompt, "priority": priority,
    }

    position = await job_queue.submit(
        job_id=job_id,
        job_type="extend",
        priority=pri,
        prompt=req.prompt,
        coroutine_factory=lambda jid=job_id, r=req: _run_extend(jid, r),
    )

    return QueueSubmitResponse(
        job_id=job_id, position=position, queue_length=job_queue.get_queue_length(),
    )


async def _run_retake(job_id: str, req: RetakeRequest) -> None:
    """Execute retake generation in background."""
    jobs[job_id]["status"] = "running"

    async def progress_cb(step: int, total: int, pct: float, preview_frame: str | None = None, *, status: str | None = None) -> None:
        jobs[job_id]["progress"] = pct
        await _broadcast_progress(job_id, step, total, pct, preview_frame=preview_frame, status=status)

    try:
        result = await retake_pipeline.generate(
            source_video_path=req.source_video_path,
            prompt=req.prompt,
            start_time_s=req.start_time_s,
            end_time_s=req.end_time_s,
            steps=req.steps,
            seed=_resolve_seed(req.seed),
            fps=req.fps,
            model_repo_id=_current_video_model(),
            negative_prompt=req.negative_prompt,
            progress_callback=progress_cb,
        )
        jobs[job_id]["status"] = "completed"
        jobs[job_id]["progress"] = 1.0
        jobs[job_id]["result"] = {
            "job_id": result.job_id,
            "output_path": result.output_path,
            "duration_seconds": result.duration_seconds,
            "memory_after": result.memory_after,
            "stages": result.stages,
        }
        await _broadcast_progress(job_id, 0, 0, 1.0, done=True)
        log.info("Retake %s completed in %.2fs", job_id, result.duration_seconds)

        try:
            from engine.ffmpeg_utils import probe_video_info
            w, h, dur = probe_video_info(result.output_path)
            total_frames = round(dur * req.fps)
        except Exception:
            w, h, total_frames = 0, 0, 0

        history_store.add_entry(
            job_id=job_id,
            prompt=req.prompt,
            output_path=result.output_path,
            duration_seconds=result.duration_seconds,
            width=w,
            height=h,
            num_frames=total_frames,
            fps=req.fps,
            seed=_resolve_seed(req.seed),
            generation_type="retake",
        )

    except Exception as e:
        jobs[job_id]["status"] = "failed"
        jobs[job_id]["error"] = str(e)
        log.error("Retake %s failed: %s", job_id, e)
        await _broadcast_progress(job_id, 0, 0, 0.0, error=str(e))


async def _run_extend(job_id: str, req: ExtendRequest) -> None:
    """Execute video extension in background."""
    jobs[job_id]["status"] = "running"

    async def progress_cb(step: int, total: int, pct: float, preview_frame: str | None = None, *, status: str | None = None) -> None:
        jobs[job_id]["progress"] = pct
        await _broadcast_progress(job_id, step, total, pct, preview_frame=preview_frame, status=status)

    try:
        result = await extend_pipeline.generate(
            source_video_path=req.source_video_path,
            prompt=req.prompt,
            direction=req.direction,
            extension_frames=req.extension_frames,
            steps=req.steps,
            seed=_resolve_seed(req.seed),
            fps=req.fps,
            model_repo_id=_current_video_model(),
            negative_prompt=req.negative_prompt,
            progress_callback=progress_cb,
        )
        jobs[job_id]["status"] = "completed"
        jobs[job_id]["progress"] = 1.0
        jobs[job_id]["result"] = {
            "job_id": result.job_id,
            "output_path": result.output_path,
            "duration_seconds": result.duration_seconds,
            "memory_after": result.memory_after,
            "stages": result.stages,
        }
        await _broadcast_progress(job_id, 0, 0, 1.0, done=True)
        log.info("Extend %s completed in %.2fs", job_id, result.duration_seconds)

        # Probe output for history entry
        try:
            from engine.ffmpeg_utils import probe_video_info
            w, h, dur = probe_video_info(result.output_path)
            total_frames = round(dur * req.fps)
        except Exception:
            w, h, total_frames = 0, 0, req.extension_frames

        history_store.add_entry(
            job_id=job_id,
            prompt=req.prompt,
            output_path=result.output_path,
            duration_seconds=result.duration_seconds,
            width=w,
            height=h,
            num_frames=total_frames,
            fps=req.fps,
            seed=_resolve_seed(req.seed),
            generation_type="extend",
        )

    except Exception as e:
        jobs[job_id]["status"] = "failed"
        jobs[job_id]["error"] = str(e)
        log.error("Extend %s failed: %s", job_id, e)
        await _broadcast_progress(job_id, 0, 0, 0.0, error=str(e))


# --- Prompt enhancement endpoint ---

@app.post("/api/v1/prompt/enhance")
async def enhance_prompt(req: EnhanceRequest):
    """Enhance a prompt using Gemma 3 12B via subprocess."""
    _require_models(video=False)
    try:
        enhanced = await run_prompt_enhance(
            prompt=req.prompt,
            is_i2v=req.is_i2v,
            model_repo_id=_current_video_model(),
        )
        return EnhanceResponse(original=req.prompt, enhanced=enhanced)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Enhancement failed: {e}")


# --- Queue endpoints ---

@app.get("/api/v1/queue")
async def list_queue():
    """Return the current queue state with positions, ETA, and progress.

    Returns a list of jobs sorted by execution order: running job first,
    then queued jobs in priority order.
    """
    queue_state = job_queue.get_queue_state()

    # Enrich with progress from jobs dict
    for item in queue_state["jobs"]:
        jid = item["job_id"]
        if jid in jobs:
            item["progress"] = jobs[jid]["progress"]
            item["status"] = jobs[jid]["status"]
        else:
            item["progress"] = 0.0

    return queue_state


@app.post("/api/v1/queue/{job_id}/cancel")
async def cancel_job(job_id: str):
    """Cancel a queued or running job.

    For queued jobs, removes them from the queue.
    For running jobs, cancels the asyncio task.
    """
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    success = await job_queue.cancel(job_id)
    if success:
        jobs[job_id]["status"] = "cancelled"
        await _broadcast_progress(job_id, 0, 0, 0.0, error="Cancelled by user")
        return {"success": True}

    # Job might already be completed/failed
    if jobs[job_id]["status"] in ("completed", "failed", "cancelled"):
        return {"success": False, "error": f"Job already {jobs[job_id]['status']}"}

    jobs[job_id]["status"] = "cancelled"
    return {"success": True}


@app.post("/api/v1/queue/{job_id}/priority")
async def change_priority(job_id: str, req: PriorityRequest):
    """Change the priority of a queued job.

    Only works for jobs that are still queued (not running or completed).
    """
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    new_pri = _PRIORITY_MAP.get(req.priority)
    if new_pri is None:
        raise HTTPException(status_code=400, detail=f"Invalid priority: {req.priority}")

    success = await job_queue.reorder(job_id, new_pri)
    if not success:
        raise HTTPException(
            status_code=400,
            detail="Job cannot be reordered (not in queued state)",
        )

    jobs[job_id]["priority"] = req.priority
    return {"success": True, "new_priority": req.priority}


@app.get("/api/v1/queue/{job_id}")
async def get_job(job_id: str):
    """Get status of a specific job including queue position."""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    result = dict(jobs[job_id])

    # Add queue position if still queued
    queued_job = job_queue.get_job(job_id)
    if queued_job is not None and queued_job.state == "queued":
        queue_state = job_queue.get_queue_state()
        for item in queue_state["jobs"]:
            if item["job_id"] == job_id:
                result["position"] = item["position"]
                result["eta_seconds"] = item.get("eta_seconds")
                break

    return result


# --- History endpoints ---

@app.get("/api/v1/history")
async def get_history(limit: int = 100):
    """Return generation history, newest first.

    Args:
        limit: Maximum number of entries to return (default 100).
    """
    return history_store.get_entries(limit=min(limit, 100))


@app.delete("/api/v1/history/{job_id}")
async def delete_history_entry(job_id: str):
    """Remove a history entry by job_id."""
    found = history_store.delete_entry(job_id)
    if not found:
        raise HTTPException(status_code=404, detail=f"History entry '{job_id}' not found")
    return {"success": True}


# --- Preset endpoints ---


class CreatePresetRequest(BaseModel):
    """Request to create a new parameter preset."""
    name: str = Field(..., min_length=1, max_length=100)
    params: dict[str, Any] = Field(...)


@app.get("/api/v1/presets")
async def list_presets():
    """Return all parameter presets (built-ins + user-created)."""
    return preset_manager.list_presets()


@app.post("/api/v1/presets")
async def create_preset(req: CreatePresetRequest):
    """Create a new user parameter preset."""
    preset = preset_manager.create_preset(name=req.name, params=req.params)
    return preset


@app.delete("/api/v1/presets/{preset_id}")
async def delete_preset(preset_id: str):
    """Delete a user preset by ID. Built-in presets cannot be deleted."""
    found = preset_manager.delete_preset(preset_id)
    if not found:
        raise HTTPException(
            status_code=404,
            detail=f"Preset '{preset_id}' not found or is a built-in preset",
        )
    return {"success": True}


# --- WebSocket progress ---

@app.websocket("/ws/progress/{job_id}")
async def ws_progress(websocket: WebSocket, job_id: str):
    """Stream generation progress via WebSocket."""
    await websocket.accept()

    if job_id not in ws_connections:
        ws_connections[job_id] = []
    ws_connections[job_id].append(websocket)

    try:
        # Send current state immediately, including queue position
        if job_id in jobs:
            msg: dict[str, Any] = {
                "job_id": job_id,
                "status": jobs[job_id]["status"],
                "progress": jobs[job_id]["progress"],
                "queue_length": job_queue.get_queue_length(),
            }
            # Add position if queued
            queued_job = job_queue.get_job(job_id)
            if queued_job is not None and queued_job.state == "queued":
                for item in job_queue.get_queue_state()["jobs"]:
                    if item["job_id"] == job_id:
                        msg["position"] = item["position"]
                        msg["eta_seconds"] = item.get("eta_seconds")
                        break
            await websocket.send_json(msg)

        # Keep connection alive until client disconnects
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        if job_id in ws_connections:
            ws_connections[job_id] = [
                ws for ws in ws_connections[job_id] if ws != websocket
            ]


async def _broadcast_progress(
    job_id: str,
    step: int,
    total_steps: int,
    pct: float,
    done: bool = False,
    error: str | None = None,
    preview_frame: str | None = None,
    status: str | None = None,
) -> None:
    """Broadcast progress update to all WebSocket connections for a job."""
    if job_id not in ws_connections:
        return

    memory = get_memory_stats()
    msg: dict[str, Any] = {
        "job_id": job_id,
        "step": step,
        "total_steps": total_steps,
        "pct": round(pct, 4),
        "memory": memory,
        "done": done,
        "error": error,
        "queue_length": job_queue.get_queue_length(),
    }

    if preview_frame is not None:
        msg["preview_frame"] = preview_frame

    if status is not None:
        msg["status"] = status

    dead: list[WebSocket] = []
    for ws in ws_connections[job_id]:
        try:
            await ws.send_json(msg)
        except Exception:
            dead.append(ws)

    for ws in dead:
        ws_connections[job_id].remove(ws)


async def _broadcast_training(job_id: str, event: dict) -> None:
    """Broadcast a training event dict to all WebSocket connections for a job."""
    if job_id not in ws_connections:
        return
    dead: list[WebSocket] = []
    for ws in ws_connections[job_id]:
        try:
            await ws.send_json(event)
        except Exception:
            dead.append(ws)
    for ws in dead:
        ws_connections[job_id].remove(ws)


# --- LoRA endpoints ---

@app.get("/api/v1/loras", response_model=list[LoRAInfoResponse])
async def list_loras():
    """List all available LoRAs with metadata and loaded state."""
    loras = lora_manager.list_loras()
    return [LoRAInfoResponse(**vars(lora)) for lora in loras]


@app.post("/api/v1/loras/load", response_model=SuccessResponse)
async def load_lora(req: LoadLoRARequest):
    """Load (activate) a LoRA by ID with optional strength."""
    try:
        lora_manager.load_lora(req.lora_id, strength=req.strength)
        return SuccessResponse(
            success=True,
            message=f"LoRA '{req.lora_id}' loaded (strength={req.strength:.2f})",
        )
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"LoRA '{req.lora_id}' not found")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/v1/loras/unload/{lora_id}", response_model=SuccessResponse)
async def unload_lora(lora_id: str):
    """Unload (deactivate) a LoRA by ID."""
    lora_manager.unload_lora(lora_id)
    return SuccessResponse(success=True, message=f"LoRA '{lora_id}' unloaded")


@app.put("/api/v1/loras/{lora_id}/strength", response_model=SuccessResponse)
async def update_lora_strength(lora_id: str, req: UpdateLoRAStrengthRequest):
    """Update the strength of an active LoRA."""
    lora_manager.update_strength(lora_id, req.strength)
    return SuccessResponse(
        success=True,
        message=f"LoRA '{lora_id}' strength updated to {req.strength:.2f}",
    )


@app.post("/api/v1/loras/import", response_model=LoRAInfoResponse)
async def import_lora(req: ImportLoRARequest):
    """Import a .safetensors LoRA file into the LoRA directory."""
    try:
        info = lora_manager.import_lora(req.source_path)
        return LoRAInfoResponse(**vars(info))
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"File not found: {req.source_path}")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


# --- Training dataset endpoints ---

_DATASET_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _safe_dataset_id(dataset_id: str) -> str:
    """Validate a dataset_id against the allowed pattern and return it.

    Accepts only identifiers matching ``[A-Za-z0-9_-]{1,64}``.  Any other
    value — including path-traversal sequences such as ``..`` or values
    containing ``/`` — is rejected with HTTP 400.

    Args:
        dataset_id: The raw dataset identifier to validate.

    Returns:
        The validated dataset_id (unchanged if valid).

    Raises:
        HTTPException: 400 if the id contains path-traversal sequences or
            characters outside [A-Za-z0-9_-].
    """
    if not _DATASET_ID_RE.match(dataset_id):
        raise HTTPException(status_code=400, detail="Invalid dataset_id")
    return dataset_id


class CreateDatasetRequest(BaseModel):
    """Request to create a new training dataset."""
    dataset_id: str = Field(..., min_length=1)


class ManifestEntryRequest(BaseModel):
    """A single manifest entry with caption and video path."""
    caption: str
    video: str


class PutManifestRequest(BaseModel):
    """Request body for PUT manifest."""
    entries: list[ManifestEntryRequest]


@app.post("/api/v1/training/datasets")
async def create_training_dataset(req: CreateDatasetRequest):
    """Create a new training dataset directory with clips/ and captions/ subdirs.

    Args:
        req: Request body containing the dataset_id.

    Returns:
        JSON with dataset_id of the created dataset.
    """
    dataset_id = _safe_dataset_id(req.dataset_id)
    dataset_store.create_dataset(dataset_id)
    return {"id": dataset_id, "clip_count": 0, "disk_bytes": 0, "has_precomputed": False}


@app.get("/api/v1/training/datasets")
async def list_training_datasets():
    """List all training datasets with clip count, disk usage, and precomputed flag.

    Returns:
        List of dataset metadata dicts.
    """
    return dataset_store.list_datasets()


@app.post("/api/v1/training/datasets/{dataset_id}/clips")
async def upload_training_clip(dataset_id: str, file: UploadFile = File(...)):
    """Upload a video clip to a dataset's clips/ directory.

    Args:
        dataset_id: Target dataset identifier.
        file: Multipart video file upload.

    Returns:
        JSON with filename of the saved clip.
    """
    dataset_id = _safe_dataset_id(dataset_id)
    raw_name = file.filename or ""
    safe_name = Path(raw_name).name
    # Reject anything that is not already a bare basename — a filename carrying a
    # path component (e.g. "../evil.mp4") is a traversal attempt, not a clip name.
    if (
        not safe_name
        or safe_name in {".", ".."}
        or "/" in raw_name
        or "\\" in raw_name
        or raw_name != safe_name
    ):
        raise HTTPException(status_code=400, detail="Invalid filename")
    clips = dataset_store.clips_dir(dataset_id)
    clips.mkdir(parents=True, exist_ok=True)
    dest = clips / safe_name
    if not dest.resolve().is_relative_to(clips.resolve()):
        raise HTTPException(status_code=400, detail="Invalid filename")
    dest.write_bytes(await file.read())
    return {"success": True, "message": safe_name}


@app.put("/api/v1/training/datasets/{dataset_id}/manifest")
async def put_training_manifest(dataset_id: str, req: PutManifestRequest):
    """Validate and write the manifest for a training dataset.

    Builds the manifest (raises 400 on empty captions), runs per-clip media
    validation, computes adequacy warnings, writes manifest.json, and returns
    any violations and warnings.

    Args:
        dataset_id: Target dataset identifier.
        req: Manifest entries with caption and video fields.

    Returns:
        JSON with ok, warnings list, and violations dict keyed by video path.
    """
    dataset_id = _safe_dataset_id(dataset_id)
    # Reject any entry whose video field is absolute or contains path traversal.
    for e in req.entries:
        vid_path = Path(e.video)
        if vid_path.name != e.video or e.video != Path(e.video).name:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid video path in manifest entry: {e.video!r}",
            )
    entries = [{"caption": e.caption, "video": e.video} for e in req.entries]
    try:
        manifest = dataset_store.build_manifest(entries)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    clips = dataset_store.clips_dir(dataset_id)
    violations: dict[str, list[str]] = {}
    for entry in manifest:
        clip_path = str(clips / Path(entry["video"]).name)
        clip_violations = dataset_store.validate_clip(clip_path)
        if clip_violations:
            violations[entry["video"]] = clip_violations

    warnings = dataset_store.adequacy_warnings(manifest)
    dataset_store.write_manifest(str(dataset_store.dataset_dir(dataset_id)), manifest)

    return {"ok": True, "warnings": warnings, "violations": violations}


@app.get("/api/v1/training/datasets/{dataset_id}/memory-warning")
async def training_memory_warning(dataset_id: str):
    """Tell whether the clips of a dataset are probably too long to train on this Mac.

    Args:
        dataset_id: Dataset to check.

    Returns:
        JSON with the warning, or null.
    """
    dataset_id = _safe_dataset_id(dataset_id)
    warning = await asyncio.to_thread(dataset_store.memory_warning, dataset_id, _system_ram_gb())
    return {"warning": warning}


@app.delete("/api/v1/training/datasets/{dataset_id}")
async def delete_training_dataset(dataset_id: str):
    """Delete a training dataset and all its contents.

    Args:
        dataset_id: Dataset to delete.

    Returns:
        JSON with deleted bool (True if deleted, False if not found).
    """
    dataset_id = _safe_dataset_id(dataset_id)
    deleted = dataset_store.delete_dataset(dataset_id)
    return {"success": deleted, "message": "deleted" if deleted else "dataset not found"}


# --- Export endpoints ---

@app.post("/api/v1/export/video", response_model=PathResponse)
async def export_video(req: ExportVideoRequest):
    """Re-encode a video with the specified codec and format."""
    import subprocess
    from pathlib import Path

    from engine.ffmpeg_utils import find_ffmpeg

    try:
        ffmpeg_bin = find_ffmpeg()
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="ffmpeg not found") from None

    output_dir = Path.home() / ".ltx-desktop" / "exports"
    output_dir.mkdir(parents=True, exist_ok=True)

    codec_map = {"h264": "libx264", "h265": "libx265", "hevc": "libx265", "prores": "prores_ks"}
    vcodec = codec_map.get(req.codec, "libx264")
    ext = "mov" if req.output_format == "mov" or req.codec == "prores" else "mp4"

    output_path = output_dir / f"export_{str(uuid.uuid4())[:8]}.{ext}"

    cmd = [
        ffmpeg_bin, "-y", "-i", req.video_path,
        "-c:v", vcodec, "-b:v", req.bitrate,
        "-c:a", "aac", "-b:a", "192k",
        "-pix_fmt", "yuv420p",
        str(output_path),
    ]
    result = await asyncio.get_event_loop().run_in_executor(
        None, lambda: subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    )
    if result.returncode != 0:
        raise HTTPException(status_code=500, detail=f"Export failed: {result.stderr[:200]}")
    return PathResponse(output_path=str(output_path))


@app.post("/api/v1/export/fcpxml", response_model=PathResponse)
async def export_fcpxml(req: ExportFCPXMLRequest):
    """Export a video clip as FCPXML for Final Cut Pro."""
    import json as _json
    import shutil
    import subprocess
    from pathlib import Path

    output_dir = Path.home() / ".ltx-desktop" / "exports"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"export_{str(uuid.uuid4())[:8]}.fcpxml"

    # Probe duration with ffprobe
    ffprobe_bin = shutil.which("ffprobe") or "/opt/homebrew/bin/ffprobe"
    duration_s = 4.0
    if Path(ffprobe_bin).exists():
        probe = subprocess.run(
            [ffprobe_bin, "-v", "quiet", "-print_format", "json", "-show_format", req.video_path],
            capture_output=True, text=True,
        )
        if probe.returncode == 0:
            try:
                duration_s = float(_json.loads(probe.stdout)["format"]["duration"])
            except Exception:
                pass

    # Build minimal FCPXML 1.11
    fps_num, fps_den = req.frame_rate.split("/")
    frame_duration = f"1/{fps_num}s"
    total_frames = int(duration_s * int(fps_num) / int(fps_den))
    duration_str = f"{total_frames}/{fps_num}s"
    clip_uid = str(uuid.uuid4())

    fcpxml = f'''<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE fcpxml>
<fcpxml version="1.11">
    <resources>
        <format id="r1" name="FFVideoFormat{fps_num}p" frameDuration="{frame_duration}" width="1920" height="1080"/>
        <asset id="r2" name="{req.clip_name}" uid="{clip_uid}" start="0s" duration="{duration_str}" hasVideo="1" hasAudio="1">
            <media-rep kind="original-media" src="file://{req.video_path}"/>
        </asset>
    </resources>
    <library>
        <event name="LTX Desktop Exports">
            <project name="{req.clip_name}">
                <sequence format="r1" duration="{duration_str}" tcStart="0s" tcFormat="NDF">
                    <spine>
                        <asset-clip ref="r2" offset="0s" name="{req.clip_name}" duration="{duration_str}" start="0s"/>
                    </spine>
                </sequence>
            </project>
        </event>
    </library>
</fcpxml>'''

    output_path.write_text(fcpxml, encoding="utf-8")
    log.info("FCPXML exported: %s", output_path)
    return PathResponse(output_path=str(output_path))


# --- Training run endpoints ---

async def _training_supervisor(
    run_id: str,
    job_id: str,
    dataset_id: str,
    low_ram: bool,
    rank: int,
    steps: int,
    learning_rate: float | None = None,
    seed: int | None = None,
) -> None:
    """Background task: preprocess → train → import LoRA.

    Registers each live subprocess in ``_active_training`` so the cancel
    endpoint can terminate it. On cancellation (the supervisor task is
    cancelled), marks the run cancelled and re-raises so ``finally`` still
    releases the lock and de-registers the run.
    """
    from training_lock import training_lock as _tl
    from engine.training import protocol as _proto

    if not _tl.try_acquire("training"):
        training_store.update_run(run_id, status="failed", error="Training lock held by another job")
        return

    backend_dir = Path(__file__).resolve().parent
    python_bin = get_python_binary()
    model_path, _ = get_model_repo(_current_video_model())
    data_root = str(dataset_store.dataset_dir(dataset_id))
    precomputed = dataset_store.precomputed_dir(dataset_id)
    output_dir = str(training_store.run_dir(run_id))
    task = asyncio.current_task()
    # Register before any subprocess so a cancel arriving during preprocess
    # still finds the run and can cancel the task.
    _active_training[run_id] = (task, None)

    try:
        # Materialize captions
        dataset_store.materialize_captions(dataset_id)

        # Preprocess if needed
        if not precomputed.exists():
            training_store.update_run(run_id, status="preprocessing")
            await _broadcast_training(job_id, {"type": "status", "status": "preprocessing"})
            preprocess_cmd = [
                python_bin, "-m", "engine.training.preprocess_runner",
                "--manifest", str(dataset_store.clips_dir(dataset_id)),
                "--out", data_root,
                "--model", model_path,
                "--captions-dir", str(dataset_store.captions_dir(dataset_id)),
            ]
            proc = await asyncio.create_subprocess_exec(
                *preprocess_cmd,
                stderr=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.DEVNULL,
                cwd=str(backend_dir),
            )
            _active_training[run_id] = (task, proc)
            assert proc.stderr is not None
            pp_tail: list[str] = []
            async for raw_line in proc.stderr:
                line = raw_line.decode(errors="replace").rstrip()
                pp_tail.append(line)
                if len(pp_tail) > 40:
                    pp_tail.pop(0)
                evt = _proto.parse_line(line)
                if evt:
                    await _broadcast_training(job_id, evt)
            await proc.wait()
            if proc.returncode != 0:
                pp_text = "\n".join(pp_tail)
                training_store.update_run(
                    run_id, status="failed",
                    error=pp_text[-500:] if pp_text else "preprocess_runner exited non-zero",
                )
                await _broadcast_training(job_id, {"type": "error", "message": "Preprocessing failed"})
                return

        # Train (with optional retry on Metal Impacting Interactivity)
        training_store.update_run(run_id, status="training")
        await _broadcast_training(job_id, {"type": "status", "status": "training"})

        train_cmd = [
            python_bin, "-m", "engine.training.train_runner",
            "--data-root", str(precomputed),
            "--model", model_path,
            "--text-encoder", "mlx-community/gemma-3-12b-it-4bit",  # Gemma (separate from LTX model_path)
            "--output", output_dir,
            "--steps", str(steps),
            "--rank", str(rank),
        ]
        if learning_rate is not None:
            train_cmd += ["--learning-rate", str(learning_rate)]
        if seed is not None:
            train_cmd += ["--seed", str(seed)]
        if low_ram:
            train_cmd.append("--low-ram")

        for attempt in range(2):
            stderr_tail: list[str] = []
            lora_path: str | None = None
            peak_mem_gb: float = 0.0

            proc = await asyncio.create_subprocess_exec(
                *train_cmd,
                stderr=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.DEVNULL,
                cwd=str(backend_dir),
            )
            _active_training[run_id] = (task, proc)
            assert proc.stderr is not None
            async for raw_line in proc.stderr:
                line = raw_line.decode(errors="replace").rstrip()
                stderr_tail.append(line)
                if len(stderr_tail) > 40:
                    stderr_tail.pop(0)
                evt = _proto.parse_line(line)
                if evt:
                    if evt["type"] == "step":
                        evt["total"] = steps
                    if evt["type"] == "step" and evt.get("peak_mem_gb", 0) > peak_mem_gb:
                        peak_mem_gb = evt["peak_mem_gb"]
                        # Older runs have "peak_mem_gb", an inflated MLX figure
                        training_store.update_run(run_id, peak_footprint_gb=peak_mem_gb)
                    elif evt["type"] == "done":
                        lora_path = evt["lora_path"]
                    await _broadcast_training(job_id, evt)
            await proc.wait()

            if proc.returncode == 0:
                break
            # Retry once if Metal Impacting Interactivity (thermal throttle)
            tail_text = "\n".join(stderr_tail)
            if attempt == 0 and "Impacting Interactivity" in tail_text:
                log.warning("Run %s: Metal throttle detected, retrying once", run_id)
                await _broadcast_training(job_id, {"type": "status", "status": "retrying"})
                continue
            # Failed definitively
            training_store.update_run(run_id, status="failed", error=tail_text[-500:] if tail_text else "train_runner exited non-zero")
            await _broadcast_training(job_id, {"type": "error", "message": "Training failed"})
            return

        if lora_path:
            try:
                imported = lora_manager.import_lora(lora_path)
                training_store.update_run(run_id, status="completed", lora_path=imported.path)
                await _broadcast_training(job_id, {"type": "done", "lora_path": imported.path})
            except Exception as exc:
                log.error("Run %s: LoRA import failed: %s", run_id, exc)
                training_store.update_run(run_id, status="failed", error=f"LoRA import failed: {exc}")
        else:
            training_store.update_run(run_id, status="completed")
            await _broadcast_training(job_id, {"type": "done", "lora_path": None})

    except asyncio.CancelledError:
        log.info("Run %s: cancelled", run_id)
        training_store.update_run(run_id, status="cancelled")
        try:
            await _broadcast_training(job_id, {"type": "status", "status": "cancelled"})
        except Exception:
            pass
        raise
    except Exception as exc:
        log.error("Run %s: supervisor error: %s", run_id, exc)
        training_store.update_run(run_id, status="failed", error=str(exc))
        await _broadcast_training(job_id, {"type": "error", "message": str(exc)})
    finally:
        _active_training.pop(run_id, None)
        _tl.release("training")


@app.post("/api/v1/training/preflight")
async def training_preflight(req: TrainingPreflightRequest):
    """Run 3 training steps to see whether a training run fits in memory.

    Holds the training lock meanwhile. The peak is the memory footprint of the training process,
    compared with the memory that was available before it started.

    Args:
        req: Dataset id, low_ram flag, and LoRA rank.

    Returns:
        JSON with verdict (ok/risky/oom) and peak_gb. "oom" means that macOS killed the check:
        there is no peak then.

    Raises:
        HTTPException: 500 if the check failed for another reason.
    """
    from training_lock import training_lock as _tl
    from engine.training import protocol as _proto

    _require_capability("training", "LoRA training")
    _require_models()
    dataset_id = _safe_dataset_id(req.dataset_id)

    if not _tl.try_acquire("training"):
        raise HTTPException(status_code=409, detail="Training in progress")

    backend_dir = Path(__file__).resolve().parent
    python_bin = get_python_binary()
    model_path, _ = get_model_repo(_current_video_model())
    oom = {"verdict": "oom", "peak_gb": None}

    try:
        dataset_store.materialize_captions(dataset_id)

        # Preprocess if not done yet
        precomputed = dataset_store.precomputed_dir(dataset_id)
        if not precomputed.exists():
            preprocess_cmd = [
                python_bin, "-m", "engine.training.preprocess_runner",
                "--manifest", str(dataset_store.clips_dir(dataset_id)),
                "--out", str(dataset_store.dataset_dir(dataset_id)),
                "--model", model_path,
                "--captions-dir", str(dataset_store.captions_dir(dataset_id)),
            ]
            proc = await asyncio.create_subprocess_exec(
                *preprocess_cmd,
                stderr=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.DEVNULL,
                cwd=str(backend_dir),
            )
            assert proc.stderr is not None
            pp_tail: list[str] = []
            async for raw_line in proc.stderr:
                line = raw_line.decode(errors="replace").rstrip()
                pp_tail.append(line)
                if len(pp_tail) > 40:
                    pp_tail.pop(0)
            await proc.wait()
            if _proto.was_killed(proc.returncode):
                return oom
            if proc.returncode != 0:
                pp_text = "\n".join(pp_tail)
                detail = "Preprocessing failed during preflight"
                if pp_text:
                    detail = f"{detail}: {pp_text[-200:]}"
                raise HTTPException(status_code=500, detail=detail)

        import tempfile
        with tempfile.TemporaryDirectory() as tmp_out:
            preflight_cmd = [
                python_bin, "-m", "engine.training.train_runner",
                "--data-root", str(precomputed),
                "--model", model_path,
                "--text-encoder", "mlx-community/gemma-3-12b-it-4bit",  # Gemma (separate from LTX model_path)
                "--output", tmp_out,
                "--steps", "3",
                "--rank", str(req.rank),
                "--preflight", "3",
            ]
            if req.low_ram:
                preflight_cmd.append("--low-ram")

            available_gb = get_memory_stats()["system_available_gb"]
            proc = await asyncio.create_subprocess_exec(
                *preflight_cmd,
                stderr=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.DEVNULL,
                cwd=str(backend_dir),
            )
            assert proc.stderr is not None
            peak_gb = 0.0
            tail: list[str] = []
            async for raw_line in proc.stderr:
                line = raw_line.decode(errors="replace").rstrip()
                tail = [*tail[-9:], line]
                if line.startswith("PREFLIGHT_PEAK_GB:"):
                    try:
                        peak_gb = float(line.split(":", 1)[1])
                    except ValueError:
                        pass
            await proc.wait()

        if _proto.was_killed(proc.returncode):
            return oom
        if proc.returncode != 0 or peak_gb <= 0:
            reason = (
                f"exit code {proc.returncode}" if proc.returncode else "it gave no memory figure"
            )
            last_lines = "\n".join(tail).strip()[-500:]
            raise HTTPException(
                status_code=500,
                detail=f"The memory check failed ({reason}). {last_lines}".rstrip(),
            )
        verdict = _proto.preflight_verdict(peak_gb, available_gb)
        return {"verdict": verdict, "peak_gb": round(peak_gb, 2)}

    finally:
        _tl.release("training")


@app.post("/api/v1/training/runs", response_model=TrainingRunResponse)
async def create_training_run(req: TrainingRunRequest):
    """Start a training run asynchronously.

    Creates the run record immediately and launches the supervisor as a
    background task. Returns run_id and job_id for WebSocket progress tracking.

    Args:
        req: Dataset id, training hyperparameters.

    Returns:
        JSON with run_id and job_id.
    """
    import datetime

    _require_capability("training", "LoRA training")
    _require_models()
    dataset_id = _safe_dataset_id(req.dataset_id)
    run_id = str(uuid.uuid4())
    job_id = str(uuid.uuid4())[:8]
    created_at = datetime.datetime.utcnow().isoformat() + "Z"

    config_path = str(training_store.run_dir(run_id) / "config.yaml")
    training_store.create_run(
        run_id,
        dataset_id=dataset_id,
        config_path=config_path,
        created_at=created_at,
    )
    training_store.update_run(run_id, job_id=job_id)

    asyncio.create_task(
        _training_supervisor(
            run_id=run_id,
            job_id=job_id,
            dataset_id=dataset_id,
            low_ram=req.low_ram,
            rank=req.rank,
            steps=req.steps,
            learning_rate=req.learning_rate,
            seed=req.seed,
        )
    )

    return TrainingRunResponse(run_id=run_id, job_id=job_id)


@app.post("/api/v1/training/runs/{run_id}/cancel")
async def cancel_training_run(run_id: str):
    """Cancel a running or pending training run.

    Terminates the live subprocess (if any) and cancels the supervisor task so
    the training lock is released and generation is unblocked. The supervisor's
    ``CancelledError`` handler writes status="cancelled"; if the run was not
    active (e.g. lock was never acquired) we set it here directly.

    Args:
        run_id: ID of the training run to cancel.

    Returns:
        JSON with success bool.
    """
    run = training_store.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
    if run.get("status") in ("completed", "failed", "cancelled"):
        return {"success": False, "message": f"Run is already {run['status']}"}

    entry = _active_training.pop(run_id, None)
    if entry is not None:
        task, proc = entry
        if proc is not None and proc.returncode is None:
            try:
                proc.terminate()
            except ProcessLookupError:
                pass
        if task is not None:
            task.cancel()
        # The supervisor's CancelledError handler writes status="cancelled".
        return {"success": True, "message": "cancelling"}

    # No live supervisor (pending or already-finished-but-not-marked) — set directly.
    training_store.update_run(run_id, status="cancelled")
    return {"success": True, "message": "cancelled"}


@app.get("/api/v1/training/runs")
async def list_training_runs():
    """List all training runs, newest first.

    Returns:
        List of run dicts enriched with disk_bytes.
    """
    runs = training_store.list_runs()
    for r in runs:
        r["disk_bytes"] = training_store.disk_usage_bytes(r["run_id"])
    return runs


@app.get("/api/v1/training/runs/{run_id}")
async def get_training_run(run_id: str):
    """Get a single training run record.

    Args:
        run_id: Run identifier.

    Returns:
        Run dict with disk_bytes, or 404.
    """
    run = training_store.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
    run["disk_bytes"] = training_store.disk_usage_bytes(run_id)
    return run


@app.delete("/api/v1/training/runs/{run_id}")
async def delete_training_run(run_id: str):
    """Delete a completed or failed training run and its output files.

    Args:
        run_id: Run to delete.

    Returns:
        JSON with deleted bool.
    """
    run = training_store.get_run(run_id)
    if run and run.get("status") not in ("completed", "failed", "cancelled"):
        raise HTTPException(
            status_code=409,
            detail="Cannot delete a run that is still in progress",
        )
    deleted = training_store.delete_run(run_id)
    return {"success": deleted, "message": "deleted" if deleted else "run not found"}


# --- Entry point ---

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
