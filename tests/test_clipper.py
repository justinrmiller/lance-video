from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

from lance_video.clipper import (
    _ACCURATE_SEEK_WINDOW,
    ClipError,
    _accurate_seek_args,
    extract_clip_bytes,
)
from lance_video.probe import get_meta
from lance_video.transcribe import _decode_audio_ffmpeg


def _write_and_probe(tmp_path: Path, data: bytes, name: str = "clip.mp4") -> tuple[Path, object]:
    out = tmp_path / name
    out.write_bytes(data)
    return out, get_meta(out)


def test_clip_extraction_basic(fixture_video: Path, tmp_path: Path) -> None:
    data = extract_clip_bytes(fixture_video, 2.0, 6.0)
    assert len(data) > 0
    # ftyp/moov header marker — any valid MP4 starts with an ftyp atom early on.
    assert b"ftyp" in data[:64]
    _, meta = _write_and_probe(tmp_path, data)
    assert meta.duration_s == pytest.approx(4.0, abs=0.5)


def test_clip_extraction_precise(fixture_video: Path, tmp_path: Path) -> None:
    data = extract_clip_bytes(fixture_video, 1.0, 4.0, precise=True)
    assert len(data) > 0
    _, meta = _write_and_probe(tmp_path, data, "precise.mp4")
    assert meta.duration_s == pytest.approx(3.0, abs=0.5)


def test_accurate_seek_args_small_offset_output_seeks() -> None:
    # Small start: output seek after -i (frame-accurate): -i PATH -ss start.
    args = _accurate_seek_args(Path("/x.mp4"), 2.0)
    assert args == ["-i", "/x.mp4", "-ss", "2.0"]
    assert args.index("-ss") > args.index("-i")


def test_accurate_seek_args_large_offset_two_stage() -> None:
    start = _ACCURATE_SEEK_WINDOW + 25.0
    args = _accurate_seek_args(Path("/x.mp4"), start)
    # Layout: ["-ss", coarse, "-i", PATH, "-ss", fine]
    assert args[0] == "-ss"
    i_idx = args.index("-i")
    coarse = float(args[1])
    assert args[i_idx + 2] == "-ss"  # fine seek follows -i (accurate)
    fine = float(args[i_idx + 3])
    assert coarse == pytest.approx(start - _ACCURATE_SEEK_WINDOW)
    assert coarse + fine == pytest.approx(start)


def test_clip_rejects_invalid_window(fixture_video: Path) -> None:
    with pytest.raises(ValueError):
        extract_clip_bytes(fixture_video, 5.0, 5.0)
    with pytest.raises(ValueError):
        extract_clip_bytes(fixture_video, 5.0, 4.0)


def test_clip_missing_input(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        extract_clip_bytes(tmp_path / "nope.mp4", 0.0, 2.0)


def test_clip_bad_input_raises(tmp_path: Path) -> None:
    bogus = tmp_path / "bad.mp4"
    bogus.write_bytes(b"not a video")
    with pytest.raises(ClipError):
        extract_clip_bytes(bogus, 0.0, 1.0)


def test_clip_negative_start_rejected(fixture_video: Path) -> None:
    with pytest.raises(ValueError, match="start_s"):
        extract_clip_bytes(fixture_video, -1.0, 2.0)


def test_clip_missing_ffmpeg_raises(fixture_video: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from lance_video import clipper as clipper_mod

    monkeypatch.setattr(clipper_mod.shutil, "which", lambda _cmd: None)
    with pytest.raises(ClipError, match="ffmpeg not found"):
        extract_clip_bytes(fixture_video, 0.0, 1.0)


@pytest.mark.parametrize(
    ("start_s", "end_s"),
    [(float("nan"), 2.0), (0.0, float("inf")), (float("inf"), 10.0)],
)
def test_clip_non_finite_bounds_rejected(fixture_video: Path, start_s: float, end_s: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        extract_clip_bytes(fixture_video, start_s, end_s)


def test_clip_long_gop_preserves_av_timecodes(tmp_path: Path) -> None:
    import subprocess

    import numpy as np

    from lance_video.config import FrameSamplingConfig
    from lance_video.frames import extract_keyframe

    # 16s video (8 x 2s blocks), keyframe every 6s (180 frames at 30fps).
    # Each block i has a distinct color and sine frequency (300 + i*100 Hz).
    colors = [
        ("red", (255, 0, 0)),
        ("green", (0, 255, 0)),
        ("blue", (0, 0, 255)),
        ("yellow", (255, 255, 0)),
        ("magenta", (255, 0, 255)),
        ("cyan", (0, 255, 255)),
        ("orange", (255, 128, 0)),
        ("purple", (128, 0, 255)),
    ]
    v_parts = [
        f"color=c=0x{r:02x}{g:02x}{b:02x}:s=160x120:r=30:d=2[v{i}]"
        for i, (_, (r, g, b)) in enumerate(colors)
    ]
    a_parts = [
        f"sine=frequency={300 + i * 100}:sample_rate=16000:duration=2[a{i}]"
        for i in range(len(colors))
    ]
    v_cat = "".join(f"[v{i}]" for i in range(len(colors))) + f"concat=n={len(colors)}:v=1:a=0[vout]"
    a_cat = "".join(f"[a{i}]" for i in range(len(colors))) + f"concat=n={len(colors)}:v=0:a=1[aout]"
    src = tmp_path / "long_gop_av.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-y",
            "-filter_complex",
            ";".join(v_parts + a_parts + [v_cat, a_cat]),
            "-map",
            "[vout]",
            "-map",
            "[aout]",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-g",
            "180",
            "-keyint_min",
            "180",
            "-sc_threshold",
            "0",
            "-c:a",
            "aac",
            str(src),
        ],
        check=True,
    )

    # Extract [11.0, 15.0) — past _ACCURATE_SEEK_WINDOW (10s) and off keyframe boundaries.
    clip_bytes = extract_clip_bytes(src, 11.0, 15.0, precise=True)
    clip_path, meta = _write_and_probe(tmp_path, clip_bytes, "av_clip.mp4")
    assert meta.duration_s == pytest.approx(4.0, abs=0.1)

    def _nearest(rgb: tuple[int, int, int]) -> str:
        return min(colors, key=lambda c: sum((a - b) ** 2 for a, b in zip(rgb, c[1], strict=True)))[
            0
        ]

    def _dom_freq(mp4: Path, offset_s: float) -> float:
        pcm = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-i",
                str(mp4),
                "-ss",
                f"{offset_s}",
                "-t",
                "0.5",
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-f",
                "f32le",
                "pipe:1",
            ],
            capture_output=True,
            check=True,
        ).stdout
        samples = np.frombuffer(pcm, dtype=np.float32)
        fft = np.abs(np.fft.rfft(samples * np.hanning(len(samples))))
        freqs = np.fft.rfftfreq(len(samples), 1.0 / 16000)
        return float(freqs[np.argmax(fft)])

    _, start_im = extract_keyframe(clip_path, 0.2, FrameSamplingConfig())
    _, end_im = extract_keyframe(clip_path, 3.7, FrameSamplingConfig())
    assert _nearest(start_im.getpixel((80, 60))) == "cyan"  # t=11.2 -> block 5
    assert _nearest(end_im.getpixel((80, 60))) == "purple"  # t=14.7 -> block 7
    assert _dom_freq(clip_path, 0.2) == pytest.approx(800.0, abs=25.0)
    assert _dom_freq(clip_path, 3.3) == pytest.approx(1000.0, abs=25.0)


def test_clip_normalizes_yuv444p_odd_dimensions(tmp_path: Path) -> None:
    import subprocess

    src = tmp_path / "odd_444.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=161x121:r=30:d=2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv444p",
            str(src),
        ],
        check=True,
    )
    clip_bytes = extract_clip_bytes(src, 0.0, 1.5, precise=True)
    clip_path, meta = _write_and_probe(tmp_path, clip_bytes, "norm.mp4")
    assert meta.width == 160
    assert meta.height == 120
    pix_fmt = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=pix_fmt",
            "-of",
            "csv=p=0",
            str(clip_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert pix_fmt == "yuv420p"


def test_clip_uses_first_audio_track(tmp_path: Path) -> None:
    """Clips must carry the track `transcribe` reads, not ffmpeg's preferred one."""
    src = tmp_path / "two_tracks.mkv"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-y"]
        + ["-f", "lavfi", "-i", "color=c=red:s=160x120:r=30:d=3"]
        + ["-f", "lavfi", "-i", "sine=frequency=440:duration=3"]
        + ["-f", "lavfi", "-i", "sine=frequency=1000:duration=3"]
        + ["-map", "0:v", "-map", "1:a", "-map", "2:a"]
        + ["-disposition:a:0", "0", "-disposition:a:1", "default", str(src)],
        check=True,
    )
    for precise in (True, False):
        clip = tmp_path / "clip.mp4"
        clip.write_bytes(extract_clip_bytes(src, 0.0, 2.0, precise=precise))
        audio = _decode_audio_ffmpeg(clip)
        assert audio is not None
        peak_hz = np.abs(np.fft.rfft(audio)).argmax() * 16_000 / audio.size
        assert peak_hz == pytest.approx(440, abs=5)
