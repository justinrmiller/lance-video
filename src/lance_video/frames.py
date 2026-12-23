from __future__ import annotations

import io
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

from lance_video.config import FrameSamplingConfig


class FrameExtractError(RuntimeError):
    pass


def _ffmpeg_path() -> str:
    path = shutil.which("ffmpeg")
    if not path:
        raise FrameExtractError(
            "ffmpeg not found on PATH; install ffmpeg (e.g. `brew install ffmpeg`)"
        )
    return path


def _downscale_long_edge(image: Image.Image, max_long_edge: int) -> Image.Image:
    long_edge = max(image.width, image.height)
    if long_edge <= max_long_edge:
        return image
    scale = max_long_edge / long_edge
    new_size = (max(1, int(round(image.width * scale))), max(1, int(round(image.height * scale))))
    return image.resize(new_size, Image.Resampling.LANCZOS)


def sample_times(
    start_s: float, end_s: float, cfg: FrameSamplingConfig, *, frame_eps: float
) -> tuple[float, list[float]]:
    """Return `(main, extras)` timestamps to grab for the window [start_s, end_s).

    With one frame per segment that's just `cfg.position`. With more, they sit at
    the centers of equal slices of the window and `main` is the one nearest
    `cfg.position`. Extras less than a frame apart from another are dropped.
    """
    n = cfg.frames_per_segment
    fractions = [cfg.position] if n == 1 else [(k + 0.5) / n for k in range(n)]
    fractions.sort(key=lambda f: abs(f - cfg.position))
    # `end_s` is exclusive: stay a frame short of it so position=1.0 doesn't grab
    # the next segment's first frame (or run past the video's end).
    latest = max(start_s, end_s - frame_eps)
    times: list[float] = []
    for f in fractions:
        t = min(start_s + (end_s - start_s) * f, latest)
        if all(abs(t - other) >= frame_eps for other in times):
            times.append(t)
    return times[0], sorted(times[1:])


# When `t_s` is beyond this many seconds we do a coarse input seek to
# `t_s - _ACCURATE_SEEK_WINDOW` (fast, keyframe-granular) followed by a fine
# output seek across the remaining window (frame-accurate). For small `t_s` we
# just output-seek from the start. This lands on the exact requested timestamp
# instead of the nearest preceding keyframe, which matters for long-GOP video.
_ACCURATE_SEEK_WINDOW = 10.0


def _seek_args(path: Path, t_s: float) -> list[str]:
    """Build the ffmpeg seek arguments for a frame-accurate grab at `t_s`."""
    if t_s <= _ACCURATE_SEEK_WINDOW:
        # Output seek from the start: fully accurate, cheap for small offsets.
        return ["-i", str(path), "-ss", f"{t_s}"]
    coarse = t_s - _ACCURATE_SEEK_WINDOW
    return ["-ss", f"{coarse}", "-i", str(path), "-ss", f"{_ACCURATE_SEEK_WINDOW}"]


def _last_frame_before(ffmpeg: str, path: Path, t_s: float) -> subprocess.CompletedProcess[bytes]:
    """Grab the frame still on screen at `t_s` when no later frame exists.

    Screen recordings often hold their final frame for many seconds, so seeking
    to `t_s` finds nothing. Decode from the preceding keyframe to the end,
    overwriting one image, and keep the last. `stdout` carries the image bytes.
    """
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "frame.bmp"
        args = [
            ffmpeg,
            "-nostdin",
            "-loglevel",
            "error",
            "-noaccurate_seek",
            "-ss",
            f"{t_s}",
            "-i",
            str(path),
            "-map",
            "0:V:0",
            "-fps_mode",
            "passthrough",
            "-update",
            "1",
            str(out),
        ]
        result = subprocess.run(args, capture_output=True, check=False)
        result.stdout = out.read_bytes() if out.exists() else b""
        return result


def extract_keyframe(
    path: Path,
    t_s: float,
    cfg: FrameSamplingConfig,
) -> tuple[bytes, Image.Image]:
    """Extract a single frame at `t_s` from `path`.

    Returns a (jpeg_bytes, PIL.Image) pair. The image is the post-resize RGB
    PIL image (useful for re-encoding into embedders without going back to
    disk); jpeg_bytes is the same image encoded as JPEG at
    `cfg.jpeg_quality` and downscaled to a long edge of `cfg.max_long_edge`.

    Seeking is frame-accurate (see `_seek_args`) so the extracted frame matches
    the requested timestamp rather than the nearest preceding keyframe.
    """
    if not path.exists():
        raise FileNotFoundError(path)
    if not math.isfinite(t_s) or t_s < 0:
        raise ValueError(f"t_s must be finite and >= 0, got {t_s}")

    ffmpeg = _ffmpeg_path()
    args = [
        ffmpeg,
        "-nostdin",
        "-loglevel",
        "error",
        *_seek_args(path, t_s),
        "-map",
        "0:V:0",
        "-frames:v",
        "1",
        "-f",
        "image2pipe",
        "-vcodec",
        "png",
        "pipe:1",
    ]
    result = subprocess.run(args, capture_output=True, check=False)
    if result.returncode == 0 and not result.stdout and t_s > 0:
        result = _last_frame_before(ffmpeg, path, t_s)
    if result.returncode != 0 or not result.stdout:
        raise FrameExtractError(
            f"ffmpeg frame extraction failed for {path} at t={t_s}: "
            f"{result.stderr.decode(errors='replace').strip()}"
        )

    image = Image.open(io.BytesIO(result.stdout)).convert("RGB")
    image = _downscale_long_edge(image, cfg.max_long_edge)

    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=cfg.jpeg_quality)
    return buf.getvalue(), image
