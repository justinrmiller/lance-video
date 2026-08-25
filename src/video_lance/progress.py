from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

EventKind = Literal[
    "batch_start",
    "models_start",
    "model_loaded",
    "video_start",
    "stage_start",
    "stage_progress",
    "stage_end",
    "video_end",
    "index_start",
    "index_end",
    "batch_end",
]

#: Human-readable phase names, keyed by `Stage.name`. Front ends render these
#: instead of the terse stage identifiers so a running ingest reads as a
#: sequence of phases ("transcribing audio") rather than internals ("transcribe").
STAGE_LABELS: dict[str, str] = {
    "probe": "probing metadata",
    "transcribe": "transcribing audio",
    "segment": "computing segments",
    "clip": "extracting clips",
    "frame": "extracting keyframes",
    "embed_text": "embedding transcript",
    "embed_vision": "embedding keyframes",
    "write": "writing to LanceDB",
}


@dataclass(frozen=True)
class ProgressEvent:
    """One observation from a running ingest.

    Deliberately a flat value object rather than a class hierarchy: front ends
    switch on `kind` and read the handful of fields that kind populates, and
    the whole thing stays cheap to construct inside per-segment loops.

    Indices are 0-based; `*_total` is a count. `done`/`total` describe work
    within a stage and are in `unit`s (segments, or seconds of audio).
    """

    kind: EventKind
    video: Path | None = None
    video_index: int = 0
    video_total: int = 0
    stage: str | None = None
    stage_index: int = 0
    stage_total: int = 0
    done: float = 0.0
    total: float = 0.0
    unit: str = ""
    note: str | None = None
    elapsed_s: float = 0.0
    ok: bool = True

    @property
    def stage_label(self) -> str:
        """Human phase name, falling back to the raw stage name."""
        if self.stage is None:
            return ""
        return STAGE_LABELS.get(self.stage, self.stage)

    @property
    def fraction(self) -> float | None:
        """Completion within the stage, or None when the total isn't known."""
        if self.total <= 0:
            return None
        return max(0.0, min(1.0, self.done / self.total))


ProgressCallback = Callable[[ProgressEvent], None]


def emit(callback: ProgressCallback | None, event: ProgressEvent) -> None:
    """Call `callback` if there is one. Keeps call sites free of `if` noise."""
    if callback is not None:
        callback(event)


def format_stage_detail(event: ProgressEvent) -> str:
    """Short "how far into this phase" text, e.g. `12/24 segments`.

    Shared by the CLI bars and the UI log so both describe a phase the same way.
    """
    if event.total <= 0:
        return event.note or ""
    if event.unit == "s of audio":
        return f"{event.done:.0f}/{event.total:.0f}s audio"
    return f"{int(event.done)}/{int(event.total)} {event.unit or 'items'}"


def format_duration(seconds: float) -> str:
    """`72.4` -> `1m12s`, `4.2` -> `4.2s`. Used in every front end's log lines."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, rem = divmod(int(seconds), 60)
    if minutes < 60:
        return f"{minutes}m{rem:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m{rem:02d}s"
