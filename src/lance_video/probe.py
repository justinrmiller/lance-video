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

    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video_stream is None:
        raise ProbeError(f"no video stream in {path}")

    fmt_dur = _parse_positive_float(fmt.get("duration"))
    vid_dur = _parse_positive_float(video_stream.get("duration"))
    if fmt_dur is not None and vid_dur is not None:
        duration_s = min(fmt_dur, vid_dur)
    else:
        duration_s = vid_dur or fmt_dur or 0.0

    fps = _parse_fps(str(video_stream.get("avg_frame_rate") or "0"))
    if fps <= 0.0:
        fps = _parse_fps(str(video_stream.get("r_frame_rate") or "0"))

    width = int(video_stream.get("width") or 0)
    height = int(video_stream.get("height") or 0)
    codec = str(video_stream.get("codec_name") or "")
    size_bytes = int(fmt.get("size") or path.stat().st_size)

    return VideoMeta(
        duration_s=duration_s,
        fps=fps,
        width=width,
        height=height,
        codec=codec,
        size_bytes=size_bytes,
    )
