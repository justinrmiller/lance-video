"""Shot-change detection: where the picture changes, from camera cuts to slides."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lance_video.models import IngestCancelled

# Compare frames this far apart. Slide fades spread over many source frames, so
# full-rate analysis sees only small steps and misses them.
_SAMPLE_FPS = 5
# Changes scoring below this are noise. Film cuts score about 0.3 and up, but a
# slide change beside a static camera view can be as low as 0.02.
_MIN_SCORE = 0.02
# A change must also stand out this much from its surroundings, so steady camera
# or subject motion doesn't count.
_MIN_RATIO = 4.0
_NEIGHBOR_SECONDS = 2.0
_MERGE_SECONDS = 1.0


class ShotDetectError(RuntimeError):
    pass


@dataclass(frozen=True)
class ShotChange:
    """The picture changed at `t_s`; `score` is how much, from 0 to 1."""

    t_s: float
    score: float


def detect_shot_changes(
    path: Path, *, cancel_event: threading.Event | None = None
) -> list[ShotChange]:
    """Decode `path` once and return its shot changes in time order."""
    times, scores = _frame_change_scores(path, cancel_event)
    return _pick_changes(times, scores)


def _frame_change_scores(
    path: Path, cancel_event: threading.Event | None
) -> tuple[np.ndarray, np.ndarray]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise ShotDetectError(
            "ffmpeg not found on PATH; install ffmpeg (e.g. `brew install ffmpeg`)"
        )
    # `scene` compares only brightness on YUV input, which misses cuts between
    # equally bright pictures, so convert to RGB first.
    filters = (
        f"fps={_SAMPLE_FPS},scale=320:-2,format=rgb24,select='gte(scene,0)',metadata=print:file=-"
    )
    cmd = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(path)]
    cmd += ["-map", "0:V:0", "-vf", filters, "-f", "null", "-"]
    times: list[float] = []
    scores: list[float] = []
    with (
        tempfile.TemporaryFile() as stderr,
        subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=stderr, text=True) as proc,
    ):
        assert proc.stdout is not None
        for line in proc.stdout:
            if cancel_event is not None and cancel_event.is_set():
                proc.kill()
                raise IngestCancelled
            if "pts_time:" in line:
                times.append(float(line.rsplit("pts_time:", 1)[1].split()[0]))
            elif "scene_score=" in line:
                scores.append(float(line.rsplit("=", 1)[1]))
        if proc.wait() != 0:
            stderr.seek(0)
            detail = stderr.read().decode(errors="replace").strip()
            raise ShotDetectError(f"ffmpeg failed to analyze {path}: {detail}")
    n = min(len(times), len(scores))
    return np.array(times[:n]), np.array(scores[:n])


def _pick_changes(times: np.ndarray, scores: np.ndarray) -> list[ShotChange]:
    reach = int(_NEIGHBOR_SECONDS * _SAMPLE_FPS)
    changes: list[ShotChange] = []
    # The first frame has nothing to be compared with. The second is unreliable:
    # ffmpeg scores the change in motion, so motion itself looks like a cut there.
    for i in range(2, len(scores)):
        score = float(scores[i])
        if score < _MIN_SCORE:
            continue
        # Near either end, look further the other way: with fewer neighbors, steady
        # motion looks like a cut.
        start = max(0, min(i - reach, len(scores) - 2 * reach - 1))
        neighbors = np.delete(scores[start : start + 2 * reach + 1], i - start)
        # Ignore the largest tenth so a nearby cut doesn't hide this one.
        calm = np.sort(neighbors)[: max(1, int(len(neighbors) * 0.9))]
        if score < _MIN_RATIO * float(calm.mean()):
            continue
        change = ShotChange(t_s=float(times[i]), score=min(score, 1.0))
        if changes and change.t_s - changes[-1].t_s < _MERGE_SECONDS:
            if change.score > changes[-1].score:
                changes[-1] = change
        else:
            changes.append(change)
    return changes
