from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from video_lance import discovery
from video_lance.config import Config
from video_lance.embed_text import E5Embedder
from video_lance.embed_vision import SigLIPEmbedder
from video_lance.progress import EventKind, ProgressCallback, ProgressEvent, emit
from video_lance.stages import (
    DEFAULT_STAGES,
    PipelineContext,
    Stage,
)
from video_lance.store import StoreTables
from video_lance.transcribe import WhisperTranscriber

if TYPE_CHECKING:  # `search` is imported lazily at call time (see `_build_indexes`).
    from video_lance.search import IndexStatus

logger = logging.getLogger(__name__)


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
    on_progress: ProgressCallback | None = None,
    video_index: int = 0,
    video_total: int = 1,
) -> ProcessResult:
    """Run every stage in order for one video.

    Stages mutate a fresh `PipelineContext` in place. The first stage that
    isn't ready (`is_ready` returns False) ends the run for this video — for
    a typical ingest that means `ProbeStage` flagged the video as already
    indexed and downstream stages have nothing to do.

    `on_progress` receives `video_start` / `stage_start` / `stage_progress` /
    `stage_end` / `video_end` events as the chain runs, so a front end can show
    which phase is in flight instead of a silent wait per video. Timings are
    wall-clock and measured here rather than inside each stage, so a stage
    implementation never has to know it's being watched.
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
        on_progress=on_progress,
        video_index=video_index,
        video_total=video_total,
    )

    chain = stages if stages is not None else DEFAULT_STAGES
    started = time.monotonic()

    def _event(
        kind: EventKind,
        *,
        stage: str | None = None,
        stage_index: int = 0,
        done: float = 0.0,
        note: str | None = None,
        elapsed_s: float = 0.0,
        ok: bool = True,
    ) -> ProgressEvent:
        return ProgressEvent(
            kind=kind,
            video=path,
            video_index=video_index,
            video_total=video_total,
            stage=stage,
            stage_index=stage_index,
            stage_total=len(chain),
            done=done,
            note=note,
            elapsed_s=elapsed_s,
            ok=ok,
        )

    emit(on_progress, _event("video_start"))
    try:
        for i, stage in enumerate(chain):
            if not stage.is_ready(ctx):
                # Probe sets `skipped=True` for the idempotency path; treat it
                # as success-with-no-write. Any other unready stage means the
                # previous one short-circuited, which is also fine.
                break
            logger.debug("stage %s on %s", stage.name, path)
            ctx.stage_index = i
            ctx.stage_total = len(chain)
            emit(on_progress, _event("stage_start", stage=stage.name, stage_index=i))
            stage_started = time.monotonic()
            result = stage.run(ctx)
            emit(
                on_progress,
                _event(
                    "stage_end",
                    stage=stage.name,
                    stage_index=i,
                    note=result.note,
                    elapsed_s=time.monotonic() - stage_started,
                ),
            )
    except Exception as exc:  # noqa: BLE001 - we surface the error per-video
        error = f"{type(exc).__name__}: {exc}"
        elapsed = time.monotonic() - started
        emit(on_progress, _event("video_end", ok=False, note=error, elapsed_s=elapsed))
        return ProcessResult(
            path=path,
            ok=False,
            skipped=False,
            segments_written=0,
            error=error,
            elapsed_s=elapsed,
        )

    elapsed = time.monotonic() - started
    written = 0 if ctx.skipped else len(ctx.segments)
    emit(
        on_progress,
        _event(
            "video_end",
            ok=True,
            done=written,
            note=ctx.skip_reason,
            elapsed_s=elapsed,
        ),
    )
    return ProcessResult(
        path=path,
        ok=True,
        skipped=ctx.skipped,
        segments_written=written,
        skip_reason=ctx.skip_reason,
        elapsed_s=elapsed,
    )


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
    on_progress: ProgressCallback | None = None,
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

    emit(on_progress, ProgressEvent(kind="batch_start", video_total=total))
    for i, path in enumerate(discovered):
        result = process_video(
            path,
            root,
            cfg,
            tables,
            transcriber=transcriber,
            text_embedder=text_embedder,
            vision_embedder=vision_embedder,
            force=force,
            on_progress=on_progress,
            video_index=i,
            video_total=total,
        )
        batch.results.append(result)

    if auto_index and batch.succeeded > 0:
        # Index building can take a while on a large store and produces no
        # output of its own; bracket it with events so it doesn't look like
        # the ingest hung after the last video.
        emit(on_progress, ProgressEvent(kind="index_start", video_total=total))
        started = time.monotonic()
        status = _build_indexes(tables)
        emit(
            on_progress,
            ProgressEvent(
                kind="index_end",
                video_total=total,
                note=(
                    f"fts_text={status.fts_text} vec_text={status.vec_text} "
                    f"vec_visual={status.vec_visual}"
                ),
                elapsed_s=time.monotonic() - started,
            ),
        )

    emit(on_progress, ProgressEvent(kind="batch_end", video_total=total, done=batch.written))
    return batch


def _build_indexes(tables: StoreTables) -> IndexStatus:
    """Idempotent: builds FTS + IVF where applicable, leaves existing alone.

    Imported lazily because `search` depends on `pipeline` only at call time
    (avoids the circular import setup that would otherwise need a guarded
    `if TYPE_CHECKING:`)."""
    from video_lance import search as search_mod

    status = search_mod.ensure_indexes(tables, replace=False)
    logger.info(
        "auto-index: fts_text=%s vec_text=%s vec_visual=%s",
        status.fts_text,
        status.vec_text,
        status.vec_visual,
    )
    return status
