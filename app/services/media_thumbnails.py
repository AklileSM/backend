"""Thumbnails for videos (first frame) and audio (waveform), made with ffmpeg.

ffmpeg is optional: when it isn't installed (local development on Windows, older images) these
return None and the explorer falls back to the shape's icon, which is what it always showed for
videos. Thumbnails are best effort and never fail an upload.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile

logger = logging.getLogger(__name__)

_TIMEOUT_SECONDS = 60


def ffmpeg_binary() -> str | None:
    return os.getenv("FFMPEG_BIN") or shutil.which("ffmpeg")


def _ffmpeg_command(ffmpeg: str, source: str, target: str, media_type: str) -> list[str]:
    if media_type == "audio":
        return [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", source,
            "-filter_complex", "showwavespic=s=800x600:colors=#f59e0b",
            "-frames:v", "1", target,
        ]
    # Video: a frame one second in (skips black first frames), falling back to the first
    # frame for clips shorter than that because -ss past the end yields no frame.
    return [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-ss", "1", "-i", source,
        "-frames:v", "1", "-vf", "scale=800:-2", target,
    ]


def _run(cmd: list[str]) -> bool:
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=_TIMEOUT_SECONDS, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.info("ffmpeg thumbnail failed: %s", exc)
        return False
    return proc.returncode == 0


def generate_media_thumbnail(path: str, media_type: str) -> bytes | None:
    """A 400x300 JPEG for a video or audio file, or None if it can't be made."""
    ffmpeg = ffmpeg_binary()
    if not ffmpeg:
        return None
    from app.services.storage import storage_service

    fd, frame_path = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    try:
        ok = _run(_ffmpeg_command(ffmpeg, path, frame_path, media_type))
        if (not ok or os.path.getsize(frame_path) == 0) and media_type != "audio":
            cmd = _ffmpeg_command(ffmpeg, path, frame_path, media_type)
            cmd.remove("-ss")
            cmd.remove("1")
            ok = _run(cmd)
        if not ok or os.path.getsize(frame_path) == 0:
            return None
        with open(frame_path, "rb") as fh:
            return storage_service.generate_thumbnail(fh.read())
    except Exception as exc:  # thumbnails must never fail an upload
        logger.info("Thumbnail for %s failed: %s", path, exc)
        return None
    finally:
        try:
            os.unlink(frame_path)
        except OSError:
            pass
