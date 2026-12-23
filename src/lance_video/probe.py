from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any

from lance_video.models import VideoMeta


class ProbeError(RuntimeError):
    pass


def _ffprobe_path() -> str:
    path = shutil.which("ffprobe")
    if not path:
        raise ProbeError("ffprobe not found on PATH; install ffmpeg (e.g. `brew install ffmpeg`)")
    return path


def _parse_positive_float(raw: object) -> float | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text or text.upper() == "N/A":
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    if not math.isfinite(value) or value <= 0.0:
        return None
    return value


def _parse_fps(rate_str: str) -> float:
    text = rate_str.strip()
    if not text or text.upper() == "N/A":
        return 0.0
    try:
        if "/" in text:
            num_s, den_s = text.split("/", 1)
            num = float(num_s)
            den = float(den_s)
            if den == 0.0:
                return 0.0
            value = num / den
        else:
            value = float(text)
    except ValueError:
        return 0.0
    if not math.isfinite(value) or value < 0.0:
        return 0.0
    return value


def _is_real_video_stream(stream: dict[str, Any]) -> bool:
    if stream.get("codec_type") != "video":
        return False
    disp = stream.get("disposition")
    return not (isinstance(disp, dict) and disp.get("attached_pic"))


def _parse_duration_tag(raw: object) -> float | None:
    """Parse an HH:MM:SS[.fff] container/stream duration tag into seconds."""
    if raw is None:
        return None
    text = str(raw).strip()
    if not text or text.upper() == "N/A":
        return None
    parts = text.split(":")
    if len(parts) != 3:
        return None
    try:
        hours = float(parts[0])
        minutes = float(parts[1])
        seconds = float(parts[2])
    except ValueError:
        return None
    if not (math.isfinite(hours) and math.isfinite(minutes) and math.isfinite(seconds)):
        return None
    if hours < 0.0 or minutes < 0.0 or seconds < 0.0:
        return None
    total = hours * 3600.0 + minutes * 60.0 + seconds
    return total if total > 0.0 else None


def _parse_nonneg_int(raw: object, default: int = 0) -> int:
    if raw is None:
        return default
    text = str(raw).strip()
    if not text or text.upper() == "N/A":
        return default
    try:
        value = int(text)
    except ValueError:
        return default
    return value if value >= 0 else default


def _stream_duration_tag(stream: dict[str, Any]) -> float | None:
    tags = stream.get("tags")
    if not isinstance(tags, dict):
        return None
    for key, val in tags.items():
        if str(key).lower() == "duration":
            return _parse_duration_tag(val)
    return None


def get_meta(path: Path) -> VideoMeta:
    if not path.exists():
        raise FileNotFoundError(path)

    cmd = [
        _ffprobe_path(),
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise ProbeError(f"ffprobe failed for {path}: {result.stderr.strip()}")

    data: dict[str, Any] = json.loads(result.stdout)
    fmt = data.get("format", {})
    streams = data.get("streams", [])

    video_stream = next((s for s in streams if _is_real_video_stream(s)), None)
    if video_stream is None:
        raise ProbeError(f"no video stream in {path}")

    fmt_dur = _parse_positive_float(fmt.get("duration"))
    vid_dur = _parse_positive_float(video_stream.get("duration"))
    if vid_dur is None:
        vid_dur = _stream_duration_tag(video_stream)
    if fmt_dur is not None and vid_dur is not None:
        duration_s = min(fmt_dur, vid_dur)
    else:
        duration_s = vid_dur or fmt_dur or 0.0

    fps = _parse_fps(str(video_stream.get("avg_frame_rate") or "0"))
    if fps <= 0.0:
        fps = _parse_fps(str(video_stream.get("r_frame_rate") or "0"))

    width = _parse_nonneg_int(video_stream.get("width"), default=0)
    height = _parse_nonneg_int(video_stream.get("height"), default=0)
    codec = str(video_stream.get("codec_name") or "")
    size_bytes = _parse_nonneg_int(fmt.get("size"), default=path.stat().st_size)

    return VideoMeta(
        duration_s=duration_s,
        fps=fps,
        width=width,
        height=height,
        codec=codec,
        size_bytes=size_bytes,
    )
