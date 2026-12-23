from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from lance_video import discovery
from lance_video.config import Config
from lance_video.embed_text import E5Embedder
from lance_video.embed_vision import SigLIPEmbedder
from lance_video.models import IngestCancelled
from lance_video.stages import (
    DEFAULT_STAGES,
    PipelineContext,
    Stage,
)
from lance_video.store import StoreTables
from lance_video.transcribe import WhisperTranscriber

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StageProgress:
    """Progress event emitted before and after each pipeline stage."""

    path: Path
    stage_name: str
    stage_index: int
    stage_total: int
    phase: Literal["start", "done"]
    elapsed_s: float = 0.0
    note: str | None = None
    skipped: bool = False


def format_stage_event(event: StageProgress) -> str:
    """Render a `StageProgress` event as a single human-readable log line."""
    prefix = f"  [{event.stage_index}/{event.stage_total}] {event.stage_name}"
    if event.phase == "start":
        return f"{prefix} ..."
    if event.note:
        return f"{prefix} — {event.note} ({event.elapsed_s:.1f}s)"
    return f"{prefix} ({event.elapsed_s:.1f}s)"


@dataclass
class ProcessResult:
    path: Path
    ok: bool
    skipped: bool
    segments_written: int
    error: str | None = None
    skip_reason: str | None = None
    elapsed_s: float = 0.0


@dataclass
class BatchResult:
    root: Path
    discovered: list[Path] = field(default_factory=list)
    results: list[ProcessResult] = field(default_factory=list)

    @property
    def written(self) -> int:
        return sum(r.segments_written for r in self.results)

    @property
    def succeeded(self) -> int:
        return sum(1 for r in self.results if r.ok and not r.skipped)

    @property
    def skipped(self) -> int:
        return sum(1 for r in self.results if r.skipped)

    @property
    def failed(self) -> int:
        return sum(1 for r in self.results if not r.ok)


def stream_process_video(
    path: Path,
    root: Path,
    cfg: Config,
    tables: StoreTables,
    *,
    transcriber: WhisperTranscriber,
    text_embedder: E5Embedder,
    vision_embedder: SigLIPEmbedder,
    force: bool = False,
    stages: list[Stage] | None = None,
    cancel_event: threading.Event | None = None,
) -> Iterator[StageProgress | ProcessResult]:
    """Run every stage in order for one video, yielding stage events and the final result.

    Stages mutate a fresh `PipelineContext` in place. The first stage that
    isn't ready (`is_ready` returns False) ends the run for this video — for
    a typical ingest that means `ProbeStage` flagged the video as already
    indexed and downstream stages have nothing to do.
    """
    ctx = PipelineContext(
        path=path,
        root=root,
        cfg=cfg,
        tables=tables,
        transcriber=transcriber,
        text_embedder=text_embedder,
        vision_embedder=vision_embedder,
        force=force,
        cancel_event=cancel_event,
    )

    chain = stages if stages is not None else DEFAULT_STAGES
    total = len(chain)
    t_video = time.perf_counter()
    try:
        for idx, stage in enumerate(chain, start=1):
            if not stage.is_ready(ctx):
                # Probe sets `skipped=True` for the idempotency path; treat it
                # as success-with-no-write. Any other unready stage means the
                # previous one short-circuited, which is also fine.
                break
            ctx.check_cancelled()
            logger.debug("stage %s on %s", stage.name, path)
            yield StageProgress(
                path=path,
                stage_name=stage.name,
                stage_index=idx,
                stage_total=total,
                phase="start",
            )
            t_stage = time.perf_counter()
            stage_res = stage.run(ctx)
            yield StageProgress(
                path=path,
                stage_name=stage.name,
                stage_index=idx,
                stage_total=total,
                phase="done",
                elapsed_s=time.perf_counter() - t_stage,
                note=stage_res.note,
                skipped=stage_res.skipped,
            )
    except IngestCancelled:
        raise
    except Exception as exc:  # noqa: BLE001 - we surface the error per-video
        yield ProcessResult(
            path=path,
            ok=False,
            skipped=False,
            segments_written=0,
            error=f"{type(exc).__name__}: {exc}",
            elapsed_s=time.perf_counter() - t_video,
        )
        return

    yield ProcessResult(
        path=path,
        ok=True,
        skipped=ctx.skipped,
        segments_written=0 if ctx.skipped else len(ctx.segments),
        skip_reason=ctx.skip_reason,
        elapsed_s=time.perf_counter() - t_video,
    )


def process_video(
    path: Path,
    root: Path,
    cfg: Config,
    tables: StoreTables,
    *,
    transcriber: WhisperTranscriber,
    text_embedder: E5Embedder,
    vision_embedder: SigLIPEmbedder,
    force: bool = False,
    stages: list[Stage] | None = None,
    on_stage: Callable[[StageProgress], None] | None = None,
) -> ProcessResult:
    """Run every stage in order for one video and return its `ProcessResult`."""
    final: ProcessResult | None = None
    for event in stream_process_video(
        path,
        root,
        cfg,
        tables,
        transcriber=transcriber,
        text_embedder=text_embedder,
        vision_embedder=vision_embedder,
        force=force,
        stages=stages,
    ):
        if isinstance(event, StageProgress):
            if on_stage is not None:
                on_stage(event)
        else:
            final = event
    assert final is not None
    return final


def process_directory(
    root: Path,
    cfg: Config,
    tables: StoreTables,
    *,
    transcriber: WhisperTranscriber,
    text_embedder: E5Embedder,
    vision_embedder: SigLIPEmbedder,
    force: bool = False,
    auto_index: bool = True,
    on_video_start: Callable[[int, int, Path], None] | None = None,
    on_stage: Callable[[StageProgress], None] | None = None,
    on_video_done: Callable[[int, int, ProcessResult], None] | None = None,
    on_index: Callable[[str], None] | None = None,
) -> BatchResult:
    """Discover videos under `root`, process each, optionally build indexes.

    Sequential for now; a `ProcessPoolExecutor` keyed on `--workers` is the
    natural next step. That requires pickleable models, which our embedder
    instances aren't — adding it sensibly is a follow-up. Threads aren't a
    useful substitute here because the model encode calls would still
    serialize on the GIL/CUDA lock.

    With `auto_index=True` (the default), `search.ensure_indexes` runs
    after the batch so that `search_text`'s hybrid FTS leg works on the
    first query. Without it, you'd see "Cannot perform full text search
    unless an INVERTED index has been created" the first time text-mode
    search hits a fresh DB. The call is idempotent; existing indexes are
    reported as `exists` and not rebuilt.
    """
    discovered = discovery.walk(root, include=cfg.include, exclude=cfg.exclude)
    batch = BatchResult(root=root, discovered=list(discovered))
    total = len(discovered)

    for idx, path in enumerate(discovered, start=1):
        if on_video_start is not None:
            on_video_start(idx, total, path)
        result = process_video(
            path,
            root,
            cfg,
            tables,
            transcriber=transcriber,
            text_embedder=text_embedder,
            vision_embedder=vision_embedder,
            force=force,
            on_stage=on_stage,
        )
        batch.results.append(result)
        if on_video_done is not None:
            on_video_done(idx, total, result)

    if auto_index and batch.succeeded > 0:
        summary = _build_indexes(tables)
        if on_index is not None:
            on_index(summary)

    return batch


def _build_indexes(tables: StoreTables) -> str:
    """Idempotent: builds FTS + IVF where applicable, leaves existing alone.

    Imported lazily because `search` depends on `pipeline` only at call time
    (avoids the circular import setup that would otherwise need a guarded
    `if TYPE_CHECKING:`)."""
    from lance_video import search as search_mod

    status = search_mod.ensure_indexes(tables, replace=False)
    summary = (
        f"fts_text={status.fts_text} vec_text={status.vec_text} "
        f"vec_visual={status.vec_visual} vec_frames={status.vec_frames}"
    )
    logger.info("auto-index: %s", summary)
    return summary
