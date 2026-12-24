from __future__ import annotations

import subprocess
import threading
from pathlib import Path

import numpy as np
import pytest

from lance_video.models import IngestCancelled
from lance_video.shots import ShotDetectError, _pick_changes, detect_shot_changes


def _render(out: Path, graph: str) -> Path:
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-filter_complex", graph]
    subprocess.run([*cmd, "-pix_fmt", "yuv420p", str(out)], check=True)
    return out


def test_finds_cuts_between_solid_colors(fixture_video: Path) -> None:
    found = [c.t_s for c in detect_shot_changes(fixture_video)]
    assert found == pytest.approx([2.0, 4.0, 6.0, 8.0], abs=0.25)


def test_motion_is_not_a_cut(tmp_path: Path) -> None:
    graph = (
        "testsrc2=s=320x180:r=24:d=5[a];"
        "smptehdbars=s=320x180:r=24:d=5,rotate=0.5*t,setsar=1[b];"
        "[a][b]concat"
    )
    found = detect_shot_changes(_render(tmp_path / "motion.mp4", graph))
    assert [c.t_s for c in found] == pytest.approx([5.0], abs=0.25)


def test_finds_a_fade(tmp_path: Path) -> None:
    graph = (
        "color=c=navy:s=320x180:r=30:d=4[a];color=c=orange:s=320x180:r=30:d=4[b];"
        "[a][b]xfade=transition=fade:duration=0.5:offset=3.5"
    )
    found = detect_shot_changes(_render(tmp_path / "fade.mp4", graph))
    assert len(found) == 1
    assert found[0].t_s == pytest.approx(3.75, abs=0.5)


def test_small_change_on_a_still_picture_counts() -> None:
    scores = np.full(100, 0.0005)
    scores[50] = 0.03
    assert [c.t_s for c in _pick_changes(np.arange(100) / 5, scores)] == [10.0]


def test_cancel_stops_detection(fixture_video: Path) -> None:
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(IngestCancelled):
        detect_shot_changes(fixture_video, cancel_event=cancel)


def test_unreadable_video_raises(tmp_path: Path) -> None:
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(ShotDetectError, match="ffmpeg failed"):
        detect_shot_changes(bad)
