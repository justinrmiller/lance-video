from __future__ import annotations

from pathlib import Path

from rich.console import Console

from video_lance.console_progress import ConsoleProgress
from video_lance.progress import (
    ProgressEvent,
    emit,
    format_duration,
    format_stage_detail,
)


def test_stage_label_falls_back_to_raw_name() -> None:
    assert ProgressEvent(kind="stage_start", stage="transcribe").stage_label == "transcribing audio"
    assert ProgressEvent(kind="stage_start", stage="mystery").stage_label == "mystery"
    assert ProgressEvent(kind="batch_start").stage_label == ""


def test_fraction_is_none_without_a_total_and_clamps_otherwise() -> None:
    assert ProgressEvent(kind="stage_progress", done=3).fraction is None
    assert ProgressEvent(kind="stage_progress", done=3, total=6).fraction == 0.5
    # A transcriber can report past the probed duration on the final segment.
    assert ProgressEvent(kind="stage_progress", done=99, total=6).fraction == 1.0


def test_format_duration_switches_units() -> None:
    assert format_duration(4.25) == "4.2s"
    assert format_duration(72.4) == "1m12s"
    assert format_duration(3725) == "1h02m05s"


def test_format_stage_detail_by_unit() -> None:
    seg = ProgressEvent(kind="stage_progress", done=3, total=10, unit="segments")
    audio = ProgressEvent(kind="stage_progress", done=12.4, total=60, unit="s of audio")
    assert format_stage_detail(seg) == "3/10 segments"
    assert format_stage_detail(audio) == "12/60s audio"
    # No total: fall back to whatever note the stage supplied.
    assert format_stage_detail(ProgressEvent(kind="stage_progress", note="warming up")) == (
        "warming up"
    )


def test_emit_tolerates_a_missing_callback() -> None:
    seen: list[ProgressEvent] = []
    event = ProgressEvent(kind="batch_start")
    emit(None, event)  # must not raise
    emit(seen.append, event)
    assert seen == [event]


def _render(events: list[ProgressEvent]) -> str:
    """Feed events through the plain (non-TTY) renderer and capture the text."""
    console = Console(record=True, width=120, force_terminal=False)
    with ConsoleProgress(console=console, live=False) as reporter:
        for event in events:
            reporter(event)
    return console.export_text()


def test_console_progress_plain_mode_logs_each_phase() -> None:
    video = Path("/videos/talk.mp4")
    text = _render(
        [
            ProgressEvent(kind="batch_start", video_total=2),
            ProgressEvent(kind="video_start", video=video, video_index=0, video_total=2),
            ProgressEvent(
                kind="stage_end",
                video=video,
                video_total=2,
                stage="transcribe",
                stage_index=1,
                stage_total=8,
                note="704 words",
                elapsed_s=23.4,
            ),
            ProgressEvent(kind="video_end", video=video, video_total=2, done=24, elapsed_s=72.0),
        ]
    )
    assert "[1/2] talk.mp4" in text
    assert "2/8 transcribing audio" in text
    assert "23.4s" in text
    assert "704 words" in text
    assert "24 segments in 1m12s" in text


def test_console_progress_reports_skips_and_failures() -> None:
    video = Path("/videos/talk.mp4")
    skipped = _render(
        [ProgressEvent(kind="video_end", video=video, note="already indexed", elapsed_s=0.2)]
    )
    assert "skipped" in skipped and "already indexed" in skipped

    failed = _render(
        [ProgressEvent(kind="video_end", video=video, ok=False, note="RuntimeError: boom")]
    )
    assert "FAILED" in failed and "RuntimeError: boom" in failed


def test_console_progress_live_mode_drives_bars_without_crashing() -> None:
    """The live path builds rich tasks; drive it once end-to-end so the task
    plumbing (add/update/advance) is exercised, not just the plain logger."""
    console = Console(record=True, width=120, force_terminal=True)
    video = Path("/videos/talk.mp4")
    with ConsoleProgress(console=console, live=True) as reporter:
        reporter.model_start("transcriber", "small.en")
        reporter.model_done("transcriber", "small.en")
        reporter(ProgressEvent(kind="batch_start", video_total=1))
        reporter(ProgressEvent(kind="video_start", video=video, video_total=1))
        reporter(
            ProgressEvent(
                kind="stage_start", video=video, stage="clip", stage_index=3, stage_total=8
            )
        )
        reporter(
            ProgressEvent(
                kind="stage_progress",
                video=video,
                stage="clip",
                stage_index=3,
                stage_total=8,
                done=5,
                total=10,
                unit="segments",
            )
        )
        reporter(
            ProgressEvent(kind="video_end", video=video, video_total=1, done=10, elapsed_s=1.0)
        )
        reporter(ProgressEvent(kind="index_start"))
        reporter(ProgressEvent(kind="index_end", note="fts_text=ok", elapsed_s=0.5))
        reporter(ProgressEvent(kind="batch_end"))

    text = console.export_text()
    assert "loaded transcriber small.en" in text
    assert "building search indexes" in text


def test_console_progress_ignores_unknown_event_kinds() -> None:
    console = Console(record=True, width=120, force_terminal=False)
    with ConsoleProgress(console=console, live=False) as reporter:
        reporter(ProgressEvent(kind="models_start"))  # no handler defined
    assert console.export_text().strip() == ""
