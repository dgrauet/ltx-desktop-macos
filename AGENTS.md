# AGENTS.md — LTX Desktop macOS (Apple Silicon + MLX Local Inference)

## Project Vision

Native macOS app replicating **LTX Desktop** (Lightricks) with **100% local inference on Apple Silicon via MLX** instead of NVIDIA/CUDA or cloud API. No existing app combines AI video generation + editing locally on Apple Silicon.

---

## Technical Context

### LTX-2.3 — The Model
- **Architecture**: Diffusion Transformer (DiT) 19B params, synchronized audio+video in single pass
- **Model capabilities**: T2V, I2V, V2V, A2V, keyframe interpolation, retake, extend (app implements T2V + I2V + retake + extend so far)
- **Tested resolutions**: up to 1280×704 on 32GB. 1920×1080 selectable in UI but untested on 32GB (likely OOMs)
- **FPS**: 24 (distilled model)
- **Audio**: built-in vocoder, synchronized generation (output noisy — quality issue)
- **Variants**: dev (CFG, 30 steps) and distilled (8+3 steps) — both supported by ltx-pipelines-mlx ≥0.14 (app pinned to 0.19.3). MLX repos ship both transformers: `dgrauet/ltx-2.3-mlx` (bf16 ~42GB), `-q8` (~21GB), `-q4` (~12GB).
- **Text encoder**: Gemma 3 12B (for video generation AND prompt enhancement via ltx-core-mlx)
- **VAE**: rebuilt for 2.3, better texture preservation
- **HuggingFace**: `Lightricks/LTX-2.3`, pre-converted MLX: `dgrauet/ltx-2.3-mlx-q8`

### LTX-2.5 (supported since 2026-09-24, ltx-2-mlx ≥0.15)
- 22B DiT, joint audio+video; **Gemma 4 12B text encoder embedded in the pack** (`gemma_model_id` ignored). Pack family auto-detected (`embedded_config.json` → `transformer.ff_bias: false`) — `engine/model_family.py` mirrors the lib's `is_ltx25_pack` without importing MLX.
- New: native multishot (write shots in order in one prompt), **auto-duration** DurationHead (`num_frames=AutoDuration`, 1–20 s), **generated keyframe slots** (`generated_keyframes`, fast motion), **diffusion video decoder** (`pipe.video_decoder="diffusion"`, experimental, ~22 GB at 1152×768×25), **DFR** (`pipeline_type="dfr"`, lib `DFRPipeline`, experimental "max detail": distilled flow + gated detailing IC-LoRA `Lightricks/LTX-2.5-22b-IC-LoRA-Pixel-Spatial-Upscaler`, optional full-res spatial pass and 0–2 temporal ×2 rounds → output fps × 2ⁿ; no CFG/negative/TeaCache/keyframe slots; Shots incompatible with rounds).
- **Not on 2.5**: TeaCache, LoRA training (trainer 2.3-only), and any library LoRA (all target 2.3). The API returns 400; the UI hides them. Prompt enhancement still works (the app uses a standalone Gemma 3).
- **IC-LoRAs exist for 2.3 and 2.5, and each works with one family only.** Every catalog entry names its `family`; `main._ic_lora_error` refuses a wrong pair, when the request arrives and again when the queued job starts, and `_require_models(ic_lora=…)` asks before downloading a missing one. The mode needs only the base files of a pack. Union Control (edges, pose, depth) is 2.3 only. Not in the catalog: Alpha-Gen (needs an empty prompt) and SDR-To-HDR (own library pipeline).
- q8 transformer ≈ 19 GB → **low-RAM streaming forced on Macs < 64 GB** (`_apply_family_rules`). Verified 32 GB: q4 distilled 768×512×25 in ~2 min.
- HF repos `dgrauet/ltx-2.5-mlx-q8` (~75 GB) / `-q4` (~47 GB) are **gated** (token + licence). Existing packs can be registered as **local models** (`POST /api/v1/models/local`, stored in `~/.ltx-desktop/local_models.json`; never deleted from disk).
- The model picked in Settings is saved in `~/.ltx-desktop/selected_model.json`. Read it through `main._current_video_model()`: when it is missing from disk, another model on disk is used instead of downloading the default q8.
- Models are stored in the HF cache, or in the folder picked in Settings (`backend/models_folder.py`, `PUT /api/v1/models/folder`, saved in `~/.ltx-desktop/models_folder.json`). Read the location from `huggingface_hub.constants.HF_HUB_CACHE` at each call, never from a hardcoded `~/.cache/huggingface`: it changes while the app runs.
- **Never download without the user's agreement.** The library downloads the whole repo of any repo ID it is given, so every route that runs a model calls `main._require_models(mode)`: 428 with the missing models, their size and the free space, which the app turns into a confirmation (`downloadConfirmation` in Swift).
- **Only the files a mode uses are downloaded** (`backend/engine/model_files.py`: files and sizes per repo): base files first (2.3 q8 29.8 GB of 87.5, q4 20.5 GB of 59.7), then the dev transformer and the stage 2 LoRA when a mode needs them (`parts_for`). They are downloaded at the revision already on disk, since each revision has its own folder. A new mode or a library upgrade that opens another file needs a change there; check with a real run on a cache that holds only these files.
- Large files can be in `hub/blobs`, a store shared by all repos (huggingface_hub ≥ 1.32, used by the app too): `models--*/blobs` then holds links to it. Delete through `ModelDownloadManager.delete_model`, never with a bare `rmtree` of `models--*`, which leaves those files on disk. Do not use `scan_cache_dir()` for it: it raises on the `._` files of exFAT drives and skips repos with a broken link. A fake store in a test needs the marker, the `.refs` list and 64-character names (`tests/hf_cache.py`, `put_shared`), or the library keeps every file.
- Download progress comes from the `tqdm_class` hook of `snapshot_download` (`backend/engine/download_progress.py`); the total and the files already on disk come from a dry run of the same request. The hook has two byte counters, written and received: with Xet the first one moves late and the second one can end lower, so both are needed.
- An interrupted file is never resumed (huggingface_hub ≥ 1.20): the app deletes the `*.incomplete` files at startup and before a new download of the same repo. Take the library's lock before deleting one, because a running download, even of another tool, holds it.

### MLX on Apple Silicon
- Unified CPU/GPU memory — no data copying
- Key packages: `mlx`, `ltx-core-mlx`, `ltx-pipelines-mlx`, `ltx-trainer-mlx` (all pinned to tag `v0.19.3` of the [ltx-2-mlx](https://github.com/dgrauet/ltx-2-mlx) monorepo); `mlx>=0.32.2`
- Weight conversion: PyTorch → MLX via [mlx-forge](https://github.com/dgrauet/mlx-forge) (`mlx-forge convert ltx-2.3`)
- Quantization: int4, int8 support

---

## Application Architecture

```
SwiftUI → HTTP/WS :8000 → FastAPI → MLX Engine (ltx-2-mlx, audio vocoder included) + ffmpeg → Apple Silicon Metal
Single subprocess: ltx-pipelines-mlx handles text encoder staging via low_memory=True
```

FastAPI in separate process for: crash isolation (OOM kills backend, not UI), GIL avoidance, WebSocket progress streaming, independent restart. See `engine/mlx_runner.py`.

### Prompt Enhancement — Gemma 3 12B
- Uses `ltx-core-mlx` text encoder's `enhance_t2v()` / `enhance_i2v()` methods
- Runs in subprocess for memory isolation
- No separate model needed — reuses the text encoder (Gemma 3 12B)

---

## Features

The phase-by-phase feature list and its status are in
[`docs/features.md`](docs/features.md). Update it when a feature ships or changes tier.

## Backend API Endpoints

### Working (real inference / real logic)
```
POST /api/v1/generate/text-to-video     POST /api/v1/generate/image-to-video
WS   /ws/progress/{job_id}
GET  /api/v1/queue                       GET  /api/v1/queue/{job_id}
POST /api/v1/queue/{job_id}/cancel       POST /api/v1/queue/{job_id}/priority
GET  /api/v1/models                      POST /api/v1/models/download
POST /api/v1/models/select               GET  /api/v1/models/download/{download_id}/status
DELETE /api/v1/models/{model_id}         POST /api/v1/prompt/enhance
POST /api/v1/export/video                POST /api/v1/export/fcpxml
GET  /api/v1/system/health               GET  /api/v1/system/memory
GET  /api/v1/history                     DELETE /api/v1/history/{job_id}
```

### Working too (LTX-2.5 / local packs)
```
POST /api/v1/models/local                DELETE /api/v1/models/local/{model_id}
```

### Working too (beta-tier in ltx-pipelines-mlx)
```
POST /api/v1/generate/retake             POST /api/v1/generate/extend
POST /api/v1/generate/ic-lora
```

### Working too (J4b P1 — LoRA training)
```
GET  /api/v1/training/datasets           POST /api/v1/training/datasets
GET  /api/v1/training/datasets/{id}      DELETE /api/v1/training/datasets/{id}
GET  /api/v1/training/datasets/{id}/memory-warning
POST /api/v1/training/preflight          POST /api/v1/training/runs
GET  /api/v1/training/runs               GET  /api/v1/training/runs/{run_id}
DELETE /api/v1/training/runs/{run_id}    POST /api/v1/training/runs/{run_id}/cancel
WS   /ws/progress/{job_id}
```

Memory on 32 GB Macs (measured): LoRA training of the 2.3 model OOMs at the first step with
25-frame clips, on q4 and q8 alike (jetsam SIGKILL 137 masked by the memory compressor; not
the GPU watchdog). Clips of **17 frames** (temporal latent 3) complete, and the peak depends on
their size: 26 GB of footprint at 512x320 (120 steps), 36 GB at 704x480 (3 steps only), on q4 with
rank 32 and low-RAM mode. Prefer 512x320 on 32 GB.
Do not trust `mx.get_peak_memory()` during training: use the footprint of the process
(`memory_manager.process_peak_footprint_gb()`, Metal and compressed memory included) or
`vm_stat`. The trainer's `stats.peak_memory_gb` is another figure: memory in use before the
first step, then every 200 steps. The preflight says "oom" only when its subprocess was killed;
a run that completed is "ok" or "risky". The app warns, without blocking, when clips have more
than 17 frames on 32 GB or less.

Fusing a LoRA into the q8 model peaked at ~34 GB (measured before ltx-2-mlx 0.19, crash in the
generation subprocess, backend survives). Below 48 GB the app therefore sets
`LTX2_LORA_MODE=unfused` for the subprocess (`mlx_runner.lora_env`), except with low-RAM
streaming; a value already in the environment wins. The q8 peak without fusion is not measured
yet. On q4 the library applies LoRAs unfused since 0.19.0; before, fusing them into the q4
weights erased most of their effect.

### Untested (code exists, no end-to-end verification with real LoRAs)
```
GET  /api/v1/loras                       POST /api/v1/loras/load
POST /api/v1/loras/unload/{lora_id}      PUT  /api/v1/loras/{lora_id}/strength
POST /api/v1/loras/import
```

---

## ⚠️ CRITICAL: Metal Memory Management

**#1 stability risk.** Without aggressive cleanup, Metal cache grows unbounded across generations → OOM after 2-4 runs.

### Rules (mandatory)
1. Call `aggressive_cleanup()` (gc.collect + mx.clear_cache + mx.eval barrier) between **every** pipeline stage
2. **Stream VAE decode** frame-by-frame to ffmpeg pipe — never decode all frames in RAM
3. **Periodic model reload** every 5 generations (auto-triggered via generation counter in memory_manager.py)
4. **Monitor** via `/api/v1/system/memory`: active, cache, peak memory + system available
5. See `engine/memory_manager.py` for implementation. Streaming VAE decode handled by `ltx-pipelines-mlx`

### Warning thresholds
UI indicators in Settings (passive warnings only — no automated actions yet):
| Condition | Severity | UI indicator |
|-----------|----------|--------------|
| cache > 2× active | Warning | Yellow |
| peak > 85% total RAM | Critical | Red |
| system available < 4GB | Critical | Red |

**Not implemented:** automated pause queue, auto-unload model, proactive alerts. Warnings are display-only.

### Marathon Test (stability gate)
10 consecutive T2V at 97 frames 768×512. Pass: no OOM, memory gen10 within 20% of gen1, no gen >2× slower than gen1.

---

## Performance Optimizations

### Current Status — ALL DISABLED
With the subprocess-per-generation architecture, none of these optimizations are active:
- **mx.compile()** — tracing overhead (~2min) paid every subprocess invocation, compiled kernels lost on exit. Net negative.
- **Kernel warm-up** — not implemented. Would help first gen but requires persistent model server.
- **Latent buffer reuse** — not implemented.

To enable these: would need persistent model server (keep model loaded across gens). Dropped — incompatible with 32GB unload/reload pattern.

### What Does NOT Help (avoid)
- KV-caching across diffusion steps (latent changes every step → invalid K/V)
- Batching (model too large for batch>1 on consumer hardware)
- Precision below int4 (quality degrades for DiT)
- `mx.set_memory_limit()` (causes premature OOM, doesn't fix fragmentation)
- Temporal sliding window on diffusion loop (breaks DiT global temporal attention)

---

## Hardware

- **Minimum**: 32GB RAM. Below that, very limited (low res, few frames)
- **Model weights**: ~21GB int8 (dominant cost, 85% of memory). Latents only ~300MB.
- **Budget (32GB)**: OS ~4GB + model ~21GB + buffers ~3GB + Metal cache ~2-4GB
- Backend detects chip/RAM via `/api/v1/system/info` but **no enforcement** — all resolutions remain selectable regardless of RAM
- **Not implemented:** RAM < 32GB warning banner, auto-limit resolution/frames based on hardware

---

## MLX Pipeline Details

### Pipeline Variants (ltx-pipelines-mlx ≥0.14)
UI `pipeline_type` → library class:
| `pipeline_type` | Class | Notes |
|---|---|---|
| `distilled` (default) | `DistilledPipeline` | half-res 8 steps → 2× neural upscale 3 steps, no CFG, fastest |
| `one-stage` | `TI2VidOneStagePipeline` | dev model + CFG at full res, 30 steps |
| `two-stage` | `TI2VidTwoStagesPipeline` | dev+CFG 30 steps → upscale + refine |
| `two-stage-hq` | `TI2VidTwoStagesHQPipeline` | res_2s sampler, 15 steps |

I2V works on every pipeline via `image=` kwarg (no dedicated I2V class since lib 0.10). Retake & extend share the unified `RetakePipeline`. `frame_rate=` is a mandatory keyword on all generate calls (lib 0.14 breaking change). `low_ram_streaming` streams DiT blocks from disk (~75% less transformer RAM); the lib auto-tiles VAE decode on HD/long runs (budget via `LTX2_VAE_DECODE_BUDGET_GB`, default 8GB).

### Progressive Diffusion Display
`generate_v23 --preview-dir D` sets `pipeline.stepwise` to `engine/preview.EmittingPreview` (lib `StepwisePreview`): every 2 steps (+ the last) it decodes **one** latent frame of the x0 prediction (middle of the clip) → WebP in `D` → `PREVIEW:<path>` on stderr → `mlx_runner` base64s + deletes it → WebSocket `preview_frame` → `NSImage`. All pipelines (both stages of two-stage ones). ~7 previews per distilled gen. **Off when `low_ram`** (keeps the VAE decoder resident, defeats block streaming) or `LTX_PREVIEW=0`. `[estimate] … ~X remaining` lines drive a per-pass countdown (`EtaTracker`) appended to the step status.

### Single-Subprocess Architecture
Single subprocess per generation. The library's `low_memory=True` handles staged loading:
load Gemma 3 12B → encode text → free Gemma → load transformer + VAE → generate → decode.
Embeddings no longer passed via npz file. See `engine/mlx_runner.py`.

---

## LTX-2.3 Prompting Guide

Structure: (1) subject appearance, (2) specific action/movement, (3) environment/lighting, (4) camera angle/movement, (5) style, (6) audio elements. One flowing paragraph, ≤200 words.

Example:
> A middle-aged woman with curly red hair wearing a green wool coat walks through a misty forest path. She looks up and smiles as sunlight breaks through the canopy. Leaves fall gently around her. Camera slowly dollies forward. Soft orchestral music. Birds chirp. Cinematic, warm color grading, shallow depth of field.

---

## Code Conventions

### Python (backend)
- Python 3.12+, `uv` package manager, `ruff` formatter/linter
- Mandatory type hints, async FastAPI endpoints, Google-style docstrings
- Dependencies: see `backend/pyproject.toml`

### Swift (frontend)
- SwiftUI (not UIKit), MVVM, Swift 5.9+, macOS 26.2+ (the MLX wheels tagged `macosx_26_0` are built for 26.2, see ml-explore/mlx#4525)
- Combine for reactive flow, async/await for backend communication

### General
- Conventional commits (feat:, fix:, docs:, refactor:)
- Branches: main, develop, feature/*. PRs required for main.

---

## Key Resources

- **LTX-2.3**: [Blog](https://ltx.io/model/model-blog/ltx-2-3-release) · [GitHub](https://github.com/Lightricks/LTX-2) · [HuggingFace](https://huggingface.co/Lightricks/LTX-2.3) · [Prompting](https://ltx.video/blog/how-to-prompt-for-ltx-2)
- **MLX**: [GitHub](https://github.com/ml-explore/mlx) · [Docs](https://ml-explore.github.io/mlx/) · [mlx-lm](https://github.com/ml-explore/mlx-lm)
- **Models**: [MLX LTX-2.3](https://huggingface.co/dgrauet/ltx-2.3-mlx-q8)
- **LTX Desktop (reference)**: [GitHub](https://github.com/Lightricks/ltx-desktop)

---

## Important Reminders

1. **Metal memory fragmentation is the #1 risk** — aggressive_cleanup() at every stage, streaming VAE, periodic model reload
2. **Prompt enhancement** runs in subprocess — library handles Gemma 3 12B lifecycle
3. **VAE decode must stream to ffmpeg** — never all frames in RAM (peak OOM trigger)
4. **ffmpeg required** — `brew install ffmpeg` or bundle static binary
5. **Dev + distilled both supported** since ltx-pipelines-mlx 0.14 — distilled stays the default (fastest); dev pipelines need 30 steps + CFG
6. **LTX-2.0 LoRAs incompatible with 2.3** — different latent space, must retrain
7. **DiT has global temporal attention** — cannot window diffusion loop or use LLM-style KV-caching
8. **1920×1080 untested on 32GB** — max verified resolution is 1280×704
9. **Generation ↔ training are mutually exclusive** — both paths acquire the `threading.Lock`-guarded `ExclusionLock`; concurrent attempts return 409. Never bypass this lock.
10. **macOS GPU watchdog** — sustained Metal work (training steps, full generation) can be SIGKILL'd when another GPU/display app is active. `engine/__init__.py` sets `AGX_RELAX_CDM_CTXSTORE_TIMEOUT=1` for the backend and all its subprocesses, which avoids most kills; set it to another value in the environment to opt out. The training supervisor retries once. Advise users to close Xcode-debugged apps, games, and screen-recording tools before training.
11. **`mx.get_peak_memory()` is unreliable during training** — it read ~6–7× the RSS on 32GB, and RSS itself leaves out Metal buffers (0.03 GB for a 0.5 GB array, footprint 0.52 GB), so the real gap is unknown. Show neither as "RAM needed": use the process footprint (`process_peak_footprint_gb()`) or system available memory.
12. **Retake and extend must not call `pipeline.load()`** — it loads the distilled transformer, and `RetakePipeline` then keeps it instead of loading the dev one that these guided modes need.
