from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from lance_video import probe as probe_mod
from lance_video.probe import ProbeError, _parse_fps, get_meta


def test_probe_fixture(fixture_video: Path) -> None:
    meta = get_meta(fixture_video)
    assert meta.duration_s == pytest.approx(10.0, abs=0.1)
    assert meta.width == 320
    assert meta.height == 240
    assert meta.fps == pytest.approx(30.0, abs=0.1)
    assert meta.codec == "h264"
    assert meta.size_bytes > 0
    assert meta.size_bytes == fixture_video.stat().st_size


def test_probe_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        get_meta(tmp_path / "nope.mp4")


def test_probe_non_video_raises(tmp_path: Path) -> None:
    bogus = tmp_path / "not_a_video.mp4"
    bogus.write_bytes(b"this is not a video")
    with pytest.raises(ProbeError):
        get_meta(bogus)


def test_parse_fps_edge_cases() -> None:
    assert _parse_fps("30/0") == 0.0
    assert _parse_fps("29.97") == pytest.approx(29.97)


def test_probe_missing_ffprobe_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "video.mp4"
    target.write_bytes(b"data")
    monkeypatch.setattr(probe_mod.shutil, "which", lambda _cmd: None)
    with pytest.raises(ProbeError, match="ffprobe not found"):
        get_meta(target)


def test_probe_no_video_stream_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "audio_only.mp4"
    target.write_bytes(b"data")
    payload = json.dumps({"format": {"duration": "5.0"}, "streams": [{"codec_type": "audio"}]})
    monkeypatch.setattr(
        probe_mod.subprocess,
        "run",
        lambda *_a, **_kw: subprocess.CompletedProcess([], 0, stdout=payload, stderr=""),
    )
    with pytest.raises(ProbeError, match="no video stream"):
        get_meta(target)
