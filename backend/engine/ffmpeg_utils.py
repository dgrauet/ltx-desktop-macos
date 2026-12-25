"""Shared ffmpeg/ffprobe utilities for the LTX Desktop backend.

Consolidates duplicate find/probe logic that was previously scattered
across generate_v23.py, vae_decoder.py, audio_mixer.py, extend.py,
and retake.py.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
from pathlib import Path

log = logging.getLogger(__name__)


def _bundled_bin_dir() -> Path | None:
    """Return bundled ``Resources/bin`` when running inside a release app."""
    backend_dir = Path(__file__).resolve().parent.parent
    bundled = backend_dir.parent / "bin"
    if (bundled / "ffmpeg").exists() and (bundled / "ffprobe").exists():
        return bundled
    return None


def _resolve_tool(name: str, env_var: str, homebrew_candidates: list[str]) -> str:
    if override := os.environ.get(env_var):
        if Path(override).exists():
            return override

    bundled = _bundled_bin_dir()
    if bundled is not None:
        candidate = bundled / name
        if candidate.exists():
            return str(candidate)

    path = shutil.which(name)
    if path:
        return path

    for candidate in homebrew_candidates:
        if Path(candidate).exists():
            return candidate

    raise FileNotFoundError(f"{name} not found. Install with: brew install ffmpeg")


def find_ffmpeg() -> str:
    """Find the ffmpeg binary on the system or in the app bundle."""
    return _resolve_tool(
        "ffmpeg",
        "LTX_FFMPEG_PATH",
        ["/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"],
    )


def find_ffprobe() -> str:
    """Find the ffprobe binary on the system or in the app bundle."""
    return _resolve_tool(
        "ffprobe",
        "LTX_FFPROBE_PATH",
        ["/opt/homebrew/bin/ffprobe", "/usr/local/bin/ffprobe"],
    )


def probe_video_info(video_path: str) -> tuple[int, int, float]:
    """Probe a video file for width, height, and duration using ffprobe.

    Args:
        video_path: Absolute path to the video file.

    Returns:
        Tuple of (width, height, duration_seconds). Falls back to
        (768, 512, 4.0) if probing fails.
    """
    try:
        ffprobe_bin = find_ffprobe()
    except FileNotFoundError:
        log.warning("ffprobe not found — using defaults 768x512 @ 4.0s")
        return 768, 512, 4.0

    if not Path(video_path).exists():
        log.warning("Source video not found: %s — using defaults", video_path)
        return 768, 512, 4.0

    cmd = [
        ffprobe_bin,
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,duration",
        "-of", "csv=p=0",
        video_path,
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        if result.returncode == 0 and result.stdout.strip():
            parts = result.stdout.strip().split(",")
            width = int(parts[0])
            height = int(parts[1])
            duration = float(parts[2]) if len(parts) > 2 else 4.0
            return width, height, duration
    except Exception:
        log.warning("ffprobe failed to read info from %s", video_path)
    return 768, 512, 4.0


def has_audio_stream(video_path: str) -> bool:
    """Check if a video file contains an audio stream.

    Args:
        video_path: Absolute path to the video file.

    Returns:
        True if the video contains at least one audio stream, False otherwise.
    """
    try:
        ffprobe_bin = find_ffprobe()
        cmd = [
            ffprobe_bin,
            "-v", "error",
            "-select_streams", "a:0",
            "-show_entries", "stream=codec_type",
            "-of", "csv=p=0",
            video_path,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        return result.returncode == 0 and "audio" in result.stdout.strip()
    except Exception:
        return False


def probe_frame_count(video_path: str) -> int:
    """Count the decoded video frames of a file using ffprobe.

    Args:
        video_path: Path to the video file.

    Returns:
        The number of decoded frames, or 0 if it cannot be determined.
    """
    try:
        ffprobe_bin = find_ffprobe()
        cmd = [
            ffprobe_bin,
            "-v", "error",
            "-count_frames",
            "-select_streams", "v:0",
            "-show_entries", "stream=nb_read_frames",
            "-of", "csv=p=0",
            video_path,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return int(result.stdout.strip()) if result.returncode == 0 else 0
    except Exception:
        return 0


def has_more_frames_than(video_path: str, limit: int) -> bool:
    """Whether a video has more than ``limit`` frames, without decoding the rest of the file.

    Args:
        video_path: Path to the video file.
        limit: Number of frames.

    Returns:
        True if it has more, False if it does not or cannot be read.
    """
    try:
        cmd = [
            find_ffprobe(),
            "-v", "error",
            "-count_frames",
            "-read_intervals", f"%+#{limit + 1}",
            "-select_streams", "v:0",
            "-show_entries", "stream=nb_read_frames",
            "-of", "csv=p=0",
            video_path,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return result.returncode == 0 and int(result.stdout.strip()) > limit
    except Exception:
        return False


def extract_edges(
    input_path: str, output_path: str, *, low: float = 0.1, high: float = 0.4,
) -> None:
    """Render a canny-edge control video from a normal video via ffmpeg.

    Uses the ``edgedetect`` filter. The output keeps the source dimensions and
    frame rate and drops audio.

    Args:
        input_path: Source video file.
        output_path: Destination mp4 path.
        low: Lower canny threshold (0-1).
        high: Upper canny threshold (0-1).

    Raises:
        FileNotFoundError: If the input file does not exist.
        RuntimeError: If ffmpeg exits non-zero.
    """
    # Coerce + clamp thresholds so the interpolated filter text is always a
    # numeric literal (no filter-graph argument injection from a caller).
    low_f = max(0.0, min(1.0, float(low)))
    high_f = max(0.0, min(1.0, float(high)))

    # Resolve paths to absolute and hand them to ffmpeg with an explicit
    # ``file:`` protocol so they cannot be reinterpreted as options or as a
    # different protocol (argv / protocol injection).
    src = Path(input_path).resolve(strict=True)
    dst = Path(output_path).resolve()

    cmd = [
        find_ffmpeg(), "-y",
        "-i", f"file:{src}",
        "-vf", f"edgedetect=low={low_f:.6f}:high={high_f:.6f}",
        "-an", f"file:{dst}",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg edge extraction failed: {proc.stderr[-500:]}")
