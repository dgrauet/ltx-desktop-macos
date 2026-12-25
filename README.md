# LTX Desktop macOS

Native macOS application for local AI video generation using **LTX-2.3** on Apple Silicon via **MLX**. No cloud required — everything runs on-device.

## What It Is

A local alternative to [Lightricks LTX Desktop](https://github.com/Lightricks/ltx-desktop) that replaces NVIDIA/CUDA inference with **MLX on Apple Silicon unified memory**. The official macOS version requires a cloud API — this project eliminates that dependency.

**Stack**: SwiftUI (native macOS app) + Python FastAPI backend + MLX inference engine (LTX-2.3, 22B params).

---

## Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| macOS | 26.2 Tahoe | Latest |
| RAM | 32 GB | 64 GB+ |
| Chip | Apple M1 Pro | M3 Max / M4 Ultra |
| Disk | 40 GB free (int4 model) | 80 GB+ free (int8 model, every pipeline) |
| Xcode | 26.2+ | Latest |
| Python | 3.12+ | 3.12 |

> **16 GB machines**: very limited — low resolutions only.

---

## Quick Start

Try LTX Desktop using a pre-compiled [development build](https://github.com/dgrauet/ltx-desktop-macos/releases)

> :warning: On first launch, macOS may show a security warning because the dev build is not notarized by Apple<br>
> Choose to keep the App and browse to `System Settings > Privacy & Security` and click `Open Anyway`.<br>

## Local Build

### 1. Install system dependencies

```bash
brew install ffmpeg uv python@3.12
```

### 2. Clone and setup

```bash
git clone <repo-url>
cd ltx-desktop-macos
bash scripts/setup.sh
```

### 3. Download models

```bash
bash scripts/download_models.sh
```

This downloads:
- `dgrauet/ltx-2.3-mlx-q8` (~30 GB) — pre-converted MLX video generation model, without the files of the dev pipelines
- `mlx-community/gemma-3-12b-it-4bit` (~8 GB) — text encoder (also used for prompt enhancement)

### 4. Start the backend

```bash
cd backend
.venv/bin/python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

### 5. Open the app

```bash
open app/LTXDesktop.xcodeproj
```

Run from Xcode (Cmd+R). The SwiftUI app auto-connects to the backend on `localhost:8000`.

---

## Architecture

```
SwiftUI App (native macOS)
    |
    | HTTP + WebSocket (localhost:8000)
    |
Python FastAPI Backend
    |
    +-- MLX Engine (DiT inference on Apple Silicon)
    +-- ffmpeg (video encoding / audio mixing)
```

Two-subprocess model for 32GB machines:
- **Subprocess A**: Gemma 3 12B 4-bit text encoding (~8.7GB peak) → exits, frees GPU
- **Subprocess B**: Transformer + VAE generation (~12.6GB peak)

The backend runs as a separate process managed by the SwiftUI app's `ProcessManager`. Crash isolation means an OOM in the ML pipeline kills only the backend — the UI stays alive and offers a restart button.

---

## Features

### Working

- **Text-to-Video (T2V)**: prompt → video with synchronized audio
- **Image-to-Video (I2V)**: drag-and-drop source image conditions the first frame
- **Synchronized audio**: audio generated in single pass (vocoder output, quality WIP)
- **Prompt enhancement**: Gemma 3 12B rewrites short prompts into detailed descriptions (via ltx-core-mlx)
- **Progressive preview**: intermediate diffusion frames streamed to UI every 2 steps
- **Two-stage upscale**: generate at half resolution, neural 2x upscale (single safetensors file from Lightricks/LTX-2.3)
- **IC-LoRAs on LTX-2.5**: colorization, layout to render, deblur and seven more, each offered only with the model it was made for
- **Batch generation queue**: priority-based job queue with cancel support
- **History view**: video archive with thumbnails, metadata, and delete
- **Model management**: download/delete models from Settings, disk usage tracking, models folder on another drive
- **Memory monitor**: real-time Metal memory stats with color-coded warnings
- **Streaming VAE decode**: frames decoded one-by-one into ffmpeg pipe (never all in RAM)
- **Export**: MP4 with H.264 encoding + AAC audio
- **LoRA**: style LoRAs and IC-LoRAs on LTX-2.3, checked with real LoRAs on the q4 model. On Macs with less than 48 GB, they are applied without being fused into the model, to save memory

### Not Yet Working

- **Retake / Extend**: real inference via ltx-pipelines-mlx, endpoints need wiring
- **FCPXML export**: endpoint exists but untested

---

## Models

| Model | Repo | Role | Size |
|-------|------|------|------|
| LTX-2.3 (int8) | `dgrauet/ltx-2.3-mlx-q8` | Video generation (transformer + VAE + audio + vocoder) | ~30 GB, +21 GB for the dev pipelines, audio-to-video, retake and extend, +8 GB for stage 2 without low-RAM mode |
| Gemma 3 12B IT (4-bit) | `mlx-community/gemma-3-12b-it-4bit` | Text encoder + prompt enhancement | ~8 GB |
| LTX-2.3 Spatial Upscaler | `Lightricks/LTX-2.3` (single file) | Neural 2x upscale | ~1 GB |

The pipeline uses `ltx-core-mlx` and `ltx-pipelines-mlx` for inference (conditioning, denoising loop, VAE encoding/decoding).

---

## Memory Management

Metal memory fragmentation is the #1 stability risk. The backend implements:

- **`aggressive_cleanup()`** at every pipeline stage boundary
- **Streaming VAE decode** to ffmpeg pipe — never all frames in RAM
- **Periodic model reload** every 5 generations to reclaim fragmented Metal buffers
- **Prompt enhancement** via Gemma 3 12B (same model as text encoder, handled by library)

---

## Performance

Measured on Apple M2 Pro 32 GB (int8 quantized distilled model, 8 steps):

| Resolution | Frames | Time |
|-----------|--------|------|
| 384x256 | 9 | ~42s |
| 768x512 | 97 | ~495s (~8 min) |
| 1280x704 | 97 | ~1650s (~27 min) |

Marathon test: 10 consecutive 97-frame generations at 768x512 — no OOM, stable timing (484-507s per gen).

---

## Prompting Guide

LTX-2.3 responds best to structured, detailed prompts:

1. **Subject**: appearance, clothing, expression
2. **Action**: specific, chronological movements
3. **Environment**: location, lighting, atmosphere
4. **Camera**: angle and motion (dolly, pan, static, tracking)
5. **Style**: cinematic, realistic, animated, color grading
6. **Audio** (optional): sounds, music, dialogue

Example:
> A young woman with short brown hair wearing a white linen shirt walks along a sun-drenched coastal path. She pauses to look at the sea, smiling slightly. Gentle ocean breeze moves her hair. Camera slowly tracks alongside her. Warm golden hour light. Soft ambient waves and distant seagulls. Cinematic, shallow depth of field.

Use the Enhance button (Cmd+E) to auto-expand short prompts.

---

## Roadmap

- Audio quality tuning (vocoder output noisy)
- Video retake & extend endpoint wiring (library support ready)
- FCPXML export for Final Cut Pro / DaVinci Resolve
- Performance: persistent model server for mx.compile() (currently disabled — incompatible with subprocess-per-gen architecture)
- Simple timeline editor (if demand warrants it)
- V2V, A2V, keyframe interpolation

---

## Known Limitations

- **~8 min per generation** at 768x512 — mx.compile() disabled (tracing overhead lost per subprocess)
- **Audio quality**: vocoder output can sound noisy
- **32 GB RAM**: text encoder and video model cannot coexist — two-subprocess architecture is mandatory
- **No 16 GB support**: model weights alone are ~21 GB

---

## License

Apache-2.0 — same as [LTX Desktop](https://github.com/Lightricks/ltx-desktop) by Lightricks.

The LTX-2.3 model weights are subject to the [LTX Model License](https://ltx.io/model/license).
