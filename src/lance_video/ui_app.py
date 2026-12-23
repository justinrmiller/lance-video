"""Gradio web UI for lance-video.

Run via the CLI:

    uv run lance-video ui --db-path ./lance-video.db

…or directly:

    uv run python -m lance_video.ui_app

Design notes
------------
The pure-function entrypoints (`run_search`, `play_clip`, `build_context`)
are exposed at module level so they're unit-testable *without* spinning up
a Gradio server. `gradio` itself is imported at module top so event handler
type annotations like `gr.SelectData` stay resolvable (the CLI lazy-imports
`ui_app.launch` instead).
"""

from __future__ import annotations

import logging
import tempfile
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gradio as gr
from PIL import Image

from lance_video import discovery, pipeline, store
from lance_video import search as search_mod
from lance_video.config import (
    DEFAULT_INCLUDE,
    Config,
    FrameSamplingConfig,
    SegmentationConfig,
)
from lance_video.device import resolve_device
from lance_video.embed_text import (
    DEFAULT_TEXT_MODEL,
    E5Embedder,
    get_text_embedder,
)
from lance_video.embed_vision import (
    DEFAULT_VISION_MODEL,
    SigLIPEmbedder,
    get_vision_embedder,
)
from lance_video.models import IngestCancelled
from lance_video.transcribe import WhisperTranscriber, get_transcriber

logger = logging.getLogger(__name__)

ALLOWED_MODES = ("text", "visual", "multi")
DEFAULT_WHISPER_MODEL = "small.en"


# -- context ------------------------------------------------------------------


@dataclass
class AppContext:
    """The mutable state the Gradio callbacks read from. Built once per
    process. Test code substitutes embedders directly.

    `device` is the *resolved* device (`cpu` / `cuda` / `mps`), not `"auto"`,
    so callers lazy-loading a Whisper transcriber for the Ingest tab can
    pass it through directly.
    """

    db_path: Path | str
    tables: store.StoreTables
    text_embedder: E5Embedder
    vision_embedder: SigLIPEmbedder
    device: str = "cpu"
    whisper_model: str = DEFAULT_WHISPER_MODEL

    def get_transcriber(self) -> WhisperTranscriber:
        """Lazy: only load Whisper weights when the Ingest tab actually runs.
        `get_transcriber` is process-cached so repeat calls are free."""
        return get_transcriber(self.whisper_model, device=self.device)


def build_context(
    db_path: Path | str,
    *,
    device: str = "auto",
    text_model: str | None = None,
    vision_model: str | None = None,
    whisper_model: str = DEFAULT_WHISPER_MODEL,
) -> AppContext:
    """Open the LanceDB store and load the embedders.

    If `db_path` doesn't exist yet, an empty store is created on the fly so
    the UI can launch cold — you can then build the index from the Ingest tab
    without dropping to the CLI first. Search over the empty store simply
    returns no results.

    Model identifiers fall back to whatever the DB was built with (read from
    the persisted metadata table), then to the project defaults — same
    precedence the `search` CLI uses.
    """
    db_path = store.normalize_db_path(db_path)

    resolved = resolve_device(device)

    db = store.connect(db_path)
    tables = store.ensure_tables(db)
    stored_text, stored_vision = store.get_embedding_models(tables)

    text_emb = get_text_embedder(
        text_model or stored_text or DEFAULT_TEXT_MODEL,
        device=resolved,
    )
    vision_emb = get_vision_embedder(
        vision_model or stored_vision or DEFAULT_VISION_MODEL,
        device=resolved,
    )
    return AppContext(
        db_path=db_path,
        tables=tables,
        text_embedder=text_emb,
        vision_embedder=vision_emb,
        device=resolved,
        whisper_model=whisper_model,
    )


# -- search -------------------------------------------------------------------


def _hit_to_state(hit: search_mod.SearchHit) -> dict[str, Any]:
    """Pickle-clean dict for the results table's hidden state row."""
    return {
        "segment_id": hit.segment_id,
        "video_id": hit.video_id,
        "idx": hit.idx,
        "start_s": hit.start_s,
        "end_s": hit.end_s,
        "text": hit.text,
        "score": hit.score,
        "source_path": hit.source_path,
        "relative_path": hit.relative_path,
        "components": dict(hit.components),
    }


SEARCH_RESULT_COLUMNS = ["#", "score", "path", "time", "text"]


def _result_row(rank: int, hit: search_mod.SearchHit) -> list[Any]:
    """One results-table row: rank, score, path, time range, text snippet."""
    path = hit.relative_path or hit.video_id
    snippet = (hit.text or "").strip().replace("\n", " ")
    if len(snippet) > 90:
        snippet = snippet[:87] + "..."
    return [rank, round(hit.score, 3), path, hit.time_range(), snippet]


def run_search(
    ctx: AppContext,
    query: str,
    mode: str,
    image: Image.Image | None,
    limit: int,
    sql_filter: str,
    visual_weight: float,
) -> tuple[list[list[Any]], list[dict[str, Any]]]:
    """Execute a search, return `(table_rows, raw_hits)`.

    `table_rows` is a list of `[#, score, path, time, text]` rows for the
    results `gr.Dataframe` (columns `SEARCH_RESULT_COLUMNS`). `raw_hits` is a
    parallel list of dicts the UI stashes in a `gr.State` so a later row-click
    can resolve the chosen segment back to its LanceDB row.
    """
    mode_clean = (mode or "").strip().lower()
    if mode_clean not in ALLOWED_MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {ALLOWED_MODES}")

    query_text = (query or "").strip()
    sql = (sql_filter or "").strip() or None
    n = max(1, int(limit))

    if mode_clean == "text":
        if not query_text:
            raise ValueError("text mode requires a query string")
        hits = search_mod.search_text(
            ctx.tables, ctx.text_embedder, query_text, limit=n, sql_filter=sql
        )
    elif mode_clean == "visual":
        if image is not None:
            hits = search_mod.search_visual(
                ctx.tables,
                ctx.vision_embedder,
                image=image,
                limit=n,
                sql_filter=sql,
            )
        elif query_text:
            hits = search_mod.search_visual(
                ctx.tables,
                ctx.vision_embedder,
                query=query_text,
                limit=n,
                sql_filter=sql,
            )
        else:
            raise ValueError("visual mode requires a query string or an image")
    else:  # multi
        if not query_text:
            raise ValueError("multi mode requires a query string")
        hits = search_mod.search_multi(
            ctx.tables,
            ctx.text_embedder,
            ctx.vision_embedder,
            query_text,
            limit=n,
            visual_weight=float(visual_weight),
            sql_filter=sql,
        )

    rows: list[list[Any]] = []
    raw: list[dict[str, Any]] = []
    for rank, hit in enumerate(hits, start=1):
        rows.append(_result_row(rank, hit))
        raw.append(_hit_to_state(hit))
    return rows, raw


# -- clip playback ------------------------------------------------------------


def play_clip(
    ctx: AppContext,
    raw_hits: list[dict[str, Any]],
    selected_index: int | None,
) -> str | None:
    """Resolve a results-table row click to a playable MP4 path.

    Reads the segment's `clip_bytes` Blob V2/V1 column out of LanceDB, writes
    it to a tempfile (Gradio's `gr.Video` wants a path), and returns the
    path. Returns `None` if the index is out of range or the segment has no
    clip stored.

    Tempfiles are intentionally not cleaned up — Gradio re-uses the same
    path while the player is showing the clip, and the OS will reclaim
    `/tmp` eventually.
    """
    if selected_index is None or not raw_hits:
        return None
    if selected_index < 0 or selected_index >= len(raw_hits):
        return None
    hit = raw_hits[selected_index]
    try:
        clip = store.read_segment_blob(ctx.tables, hit["segment_id"], "clip_bytes")
    except KeyError:
        logger.warning("no clip_bytes for %s", hit["segment_id"])
        return None
    if not clip:
        logger.warning("empty clip_bytes for %s", hit["segment_id"])
        return None

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp.write(clip)
        return tmp.name


# -- database view ------------------------------------------------------------

VIDEOS_COLUMNS = [
    "video_id",
    "relative_path",
    "duration_s",
    "fps",
    "width",
    "height",
    "size_mb",
    "segment_seconds",
    "segments",
]
SEGMENTS_COLUMNS = ["idx", "start_s", "end_s", "text"]


def selected_video_id_from_table(videos_data: Any, idx: int) -> str | None:
    """Extract the `video_id` for row `idx` from a Gradio Dataframe value."""
    if idx < 0 or videos_data is None:
        return None
    if hasattr(videos_data, "iloc"):
        n_rows = len(videos_data)
        if idx >= n_rows:
            return None
        columns = getattr(videos_data, "columns", ())
        val = (
            videos_data["video_id"].iloc[idx] if "video_id" in columns else videos_data.iloc[idx, 0]
        )
        return str(val).strip() or None
    rows: Any = videos_data.get("data", []) if isinstance(videos_data, dict) else videos_data
    if not isinstance(rows, (list, tuple)) or idx >= len(rows):
        return None
    row = rows[idx]
    if isinstance(row, dict):
        return str(row.get("video_id") or "").strip() or None
    if isinstance(row, (list, tuple)) and row:
        return str(row[0]).strip() or None
    return None


def list_videos(tables: store.StoreTables) -> list[dict[str, Any]]:
    """All rows from the `videos` table, augmented with each video's segment
    count. Used by the Database tab's top dataframe."""
    n_videos = int(tables.videos.count_rows())
    if n_videos == 0:
        return []
    rows = tables.videos.search().limit(n_videos).to_arrow().to_pylist()
    out: list[dict[str, Any]] = []
    for r in rows:
        n_segs = store.count_segments_for_video(tables, str(r["video_id"]))
        size_bytes = int(r.get("size_bytes") or 0)
        out.append(
            {
                "video_id": str(r["video_id"]),
                "relative_path": str(r.get("relative_path") or ""),
                "duration_s": round(float(r.get("duration_s") or 0.0), 2),
                "fps": round(float(r.get("fps") or 0.0), 2),
                "width": int(r.get("width") or 0),
                "height": int(r.get("height") or 0),
                "size_mb": round(size_bytes / (1024 * 1024), 2),
                "segment_seconds": round(float(r.get("segment_seconds") or 0.0), 2),
                "segments": n_segs,
            }
        )
    out.sort(key=lambda r: (r["relative_path"], r["video_id"]))
    return out


def list_segments_for_video(
    tables: store.StoreTables,
    video_id: str,
) -> list[dict[str, Any]]:
    """Lightweight segment rows for the Database tab's drill-down dataframe.
    Embeddings and blob descriptors are intentionally dropped."""
    rows = store.get_segments_for_video(tables, video_id)
    return [
        {
            "idx": int(r["idx"]),
            "start_s": round(float(r["start_s"]), 2),
            "end_s": round(float(r["end_s"]), 2),
            "text": (str(r.get("text") or "")[:160]),
        }
        for r in sorted(rows, key=lambda r: int(r["idx"]))
    ]


def db_stats_markdown(tables: store.StoreTables, db_path: Path | str | None = None) -> str:
    """One-shot Markdown summary for the Database tab header."""
    info = search_mod.db_info(tables, db_path=db_path)
    indices = "\n".join(f"  - {n}" for n in info.segment_indexes) or "  _(none built)_"
    return (
        f"**db**: `{info.db_path}`\n\n"
        f"- videos: **{info.videos}**\n"
        f"- segments: **{info.segments}**\n"
        f"- text embed model: `{info.text_embed_model or '(not set)'}`\n"
        f"- vision embed model: `{info.vision_embed_model or '(not set)'}`\n\n"
        f"**segment indexes**\n{indices}"
    )


def guide_markdown() -> str:
    """Plain-language reference for the Guide tab explaining each tab."""
    return (
        "## How this app works\n\n"
        "Every tab reads from and writes to the same LanceDB store (a local folder or an "
        "`s3://` URI). Add videos in **Ingest**, query them in **Search**, inspect or clean "
        "up the store in **Database**, and come back to **Guide** whenever you want a quick "
        "reminder of what a control does.\n\n"
        "---\n\n"
        "### Search\n"
        "Find matching clips by what was said, what is on screen, or both.\n\n"
        "- **Query**: Type a spoken phrase (for `text` or `multi`) or describe a visual scene "
        "(for `visual` or `multi`).\n"
        "- **Mode**:\n"
        "  - `text` — searches transcripts using both meaning (e5 embeddings) and exact words "
        "(BM25 full-text search), combined with reciprocal-rank fusion (RRF). Falls back to "
        "embeddings alone if no FTS index exists yet.\n"
        "  - `visual` — searches each clip's sampled keyframe using SigLIP 2 from either a "
        "text description or an uploaded reference image.\n"
        "  - `multi` — runs both e5 transcript search and SigLIP 2 visual search and blends "
        "their rankings using **Visual weight**.\n"
        "- **Limit**: Maximum number of results to return.\n"
        "- **Visual weight (multi)**: `0.0` uses only transcript similarity, `1.0` uses only "
        "visual similarity, and the default `0.4` leans slightly toward speech.\n"
        "- **Query image**: Optional reference image for `visual` mode. If an image is "
        "present, it takes precedence over the text box in `visual` mode.\n"
        "- **SQL filter**: Optional LanceDB `WHERE` clause applied before ranking, such as "
        "`start_s >= 60` or `idx >= 3`.\n"
        "- **Results & playback**: Matching clips appear in the table below the video player. "
        "Click any row to read that segment's MP4 clip out of LanceDB and play it above.\n\n"
        "---\n\n"
        "### Ingest\n"
        "Index a folder of videos (or a single file) straight from the browser.\n\n"
        "- **Videos directory**: Path to a folder or a single video file on the machine "
        "running the app (defaults to `./videos`).\n"
        "- **Include / Exclude globs**: Comma-separated filename patterns (for example "
        "`*.mp4,*.mov`). Matching is case-insensitive, so `CLIP.MOV` still matches `*.mov`.\n"
        "- **Discover**: Previews matching files and sizes without probing or modifying the "
        "database.\n"
        "- **Segmentation**:\n"
        "  - `segment_seconds` — length of each clip window.\n"
        "  - `overlap_seconds` — how much neighboring clips overlap (must be smaller than "
        "`segment_seconds`).\n"
        "  - `merge_short_tail` / `min_tail_seconds` — folds a short trailing clip into the "
        "previous clip when the tail is shorter than `min_tail_seconds`.\n"
        "  - `sentence_snap_tolerance_s` — shifts window edges to nearby sentence endings "
        "within this many seconds (`0` disables snapping).\n"
        "- **Frame sampling**: Controls which frame inside each clip is stored and visually "
        "indexed (`position` from `0.0` start to `1.0` end), plus `jpeg_quality` and "
        "`max_long_edge`.\n"
        "- **`--force`**: Re-indexes videos even if they are already in the store with the "
        "same segmentation settings (and overrides the embedding-model mismatch guard).\n"
        "- **Run ingest / Cancel**: Processes videos one at a time, streaming progress and "
        "per-stage logs as each step starts and finishes. Whisper loads lazily on the first "
        "ingest (the search embedders load at app start), and search indexes are ensured "
        "automatically afterward. **Cancel** stops cleanly mid-run before writing the "
        "in-flight video while keeping already-finished videos indexed.\n\n"
        "---\n\n"
        "### Database\n"
        "Inspect what is stored and run maintenance actions. This tab refreshes automatically "
        "when you open it.\n\n"
        "- **Summary & Refresh**: Shows the DB path, video and segment counts, persisted "
        "embedding model names, and built segment indexes. Click **Refresh** to reload "
        "manually.\n"
        "- **Rebuild indexes**: Drops and rebuilds the full-text index on `text`, plus IVF "
        "vector indexes on both embedding columns once the store has at least 256 segments.\n"
        "- **Videos & Segments tables**: Click any video row to inspect its clips and "
        "transcript snippets (first 160 characters) below.\n"
        "- **Danger zone**: Permanently deletes the selected video and all of its segments "
        "once you tick the confirmation checkbox and click **Delete selected video**.\n\n"
        "---\n\n"
        "### Guide\n"
        "You are here — this tab is a read-only reference for how the other tabs work."
    )


def delete_video_action(
    tables: store.StoreTables,
    video_id: str,
    *,
    confirm: bool,
) -> str:
    """Delete a video + its segments. The Database tab gates this behind a
    confirmation checkbox; we re-check here so callers (including tests)
    can't accidentally call the destructive path."""
    if not video_id:
        return "no video selected"
    if not confirm:
        return "confirmation required — tick the 'I understand' box and try again"
    existing = store.get_video(tables, video_id)
    if existing is None:
        return f"no row with video_id={video_id!r}"
    store.delete_video(tables, video_id)
    return f"deleted {video_id} ({existing.get('relative_path') or ''})"


def rebuild_indexes_action(tables: store.StoreTables) -> str:
    """Rebuild FTS + vector indexes. Returns a short status string."""
    status = search_mod.ensure_indexes(tables, replace=True)
    return (
        "rebuilt:\n"
        f"  - fts_text:           {status.fts_text}\n"
        f"  - vec_text_embedding: {status.vec_text}\n"
        f"  - vec_visual_embed:   {status.vec_visual}"
    )


# -- ingest view --------------------------------------------------------------

DISCOVER_COLUMNS = ["name", "relative_path", "size_mb"]


def discover_for_table(
    root: Path,
    *,
    include: tuple[str, ...] = DEFAULT_INCLUDE,
    exclude: tuple[str, ...] = (),
) -> list[dict[str, Any]]:
    """Walk `root` and return a row per matching file for the Ingest tab's
    preview dataframe. Pure — no DB / embedder access.

    Empty / whitespace-only `root` returns `[]` (Python's `Path("").exists()`
    is `True` and resolves to the current working directory, which we
    deliberately don't want to walk by accident from the UI's blank-textbox
    state)."""
    s = str(root).strip()
    if not s:
        return []
    base = Path(s)
    if not base.exists():
        return []
    base = base.resolve()
    out: list[dict[str, Any]] = []
    for path in discovery.walk(base, include=include, exclude=exclude):
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
        if base.is_file():
            rel = path.name
        else:
            try:
                rel = str(path.relative_to(base))
            except ValueError:
                rel = path.name
        out.append(
            {
                "name": path.name,
                "relative_path": rel,
                "size_mb": round(size / (1024 * 1024), 2),
            }
        )
    return out


def _build_ingest_config(
    *,
    segment_seconds: float,
    overlap_seconds: float,
    merge_short_tail: bool,
    min_tail_seconds: float = 5.0,
    sentence_snap_tolerance: float,
    frame_position: float,
    frame_jpeg_quality: int,
    frame_max_long_edge: int,
    device: str,
    whisper_model: str,
    text_model: str,
    vision_model: str,
    include: tuple[str, ...] = DEFAULT_INCLUDE,
    exclude: tuple[str, ...] = (),
) -> Config:
    return Config(
        segmentation=SegmentationConfig(
            segment_seconds=segment_seconds,
            overlap_seconds=overlap_seconds,
            merge_short_tail=merge_short_tail,
            min_tail_seconds=min_tail_seconds,
            sentence_snap_tolerance_seconds=sentence_snap_tolerance,
        ),
        frames=FrameSamplingConfig(
            position=frame_position,
            jpeg_quality=frame_jpeg_quality,
            max_long_edge=frame_max_long_edge,
        ),
        whisper_model=whisper_model,
        text_embed_model=text_model,
        vision_embed_model=vision_model,
        device=device,
        include=include,
        exclude=exclude,
    )


def run_ingest_streaming(
    ctx: AppContext,
    root: Path,
    *,
    segment_seconds: float = 30.0,
    overlap_seconds: float = 0.0,
    merge_short_tail: bool = True,
    min_tail_seconds: float = 5.0,
    sentence_snap_tolerance: float = 0.0,
    frame_position: float = 0.5,
    frame_jpeg_quality: int = 85,
    frame_max_long_edge: int = 512,
    include: tuple[str, ...] = DEFAULT_INCLUDE,
    exclude: tuple[str, ...] = (),
    force: bool = False,
    cancel_event: threading.Event | None = None,
) -> Iterator[tuple[float, str]]:
    """Yield `(progress_fraction, log_text)` throughout an ingest run.

    Gradio wires this as a streaming generator: every yield updates the UI's
    progress slider and log textbox. Cancellation is cooperative via
    `cancel_event` (avoiding Gradio's abrupt `/cancel` iterator teardown):
    when set, the run stops cleanly between stages/segments/batches before
    writing the in-flight video, indexes any completed videos, and emits a
    `cancelled — ...` summary without raising.

    All embedder model identifiers are taken from `ctx` (which resolves them
    from the persisted `_metadata` row when the store is non-empty), and
    `store.assert_or_set_embedding_models` rejects an ingest whose models differ
    from what the store was built with rather than silently mixing embedding
    spaces. The `whisper_model` can differ across runs (it's not stored).
    """
    s = str(root).strip()
    if not s:
        yield 1.0, "no path provided"
        return
    root = Path(s)
    if not root.exists():
        yield 1.0, f"path does not exist: {root}"
        return

    try:
        cfg = _build_ingest_config(
            segment_seconds=segment_seconds,
            overlap_seconds=overlap_seconds,
            merge_short_tail=merge_short_tail,
            min_tail_seconds=min_tail_seconds,
            sentence_snap_tolerance=sentence_snap_tolerance,
            frame_position=frame_position,
            frame_jpeg_quality=frame_jpeg_quality,
            frame_max_long_edge=frame_max_long_edge,
            device=ctx.device,
            whisper_model=ctx.whisper_model,
            text_model=ctx.text_embedder.model_name,
            vision_model=ctx.vision_embedder.model_name,
            include=include,
            exclude=exclude,
        )
    except ValueError as exc:
        yield 1.0, f"invalid config: {exc}"
        return

    paths = discovery.walk(root, include=cfg.include, exclude=cfg.exclude)
    if not paths:
        yield 1.0, f"no videos matched under {root}"
        return

    # Guard before loading any model weights so an aborted ingest is cheap
    # (matches the ordering in cli.ingest).
    try:
        store.assert_or_set_embedding_models(
            ctx.tables,
            text_embed_model=cfg.text_embed_model,
            vision_embed_model=cfg.vision_embed_model,
            force=force,
        )
    except store.EmbeddingModelMismatch as exc:
        yield 1.0, f"ingest aborted: {exc}"
        return

    def _is_cancelled() -> bool:
        return cancel_event is not None and cancel_event.is_set()

    t_batch = time.perf_counter()
    log: list[str] = [
        f"discovered {len(paths)} video(s) under {root}",
        f"config: segment={cfg.segmentation.segment_seconds}s "
        f"overlap={cfg.segmentation.overlap_seconds}s "
        f"merge_short_tail={cfg.segmentation.merge_short_tail} "
        f"(min_tail={cfg.segmentation.min_tail_seconds}s) "
        f"snap={cfg.segmentation.sentence_snap_tolerance_seconds}s "
        f"force={force}",
        f"loading whisper model ({ctx.whisper_model}, device={ctx.device})...",
    ]
    yield 0.0, "\n".join(log)

    n_ok = 0
    n_skip = 0
    n_fail = 0
    n_segments = 0
    last_frac = 0.0
    cancelled = False

    if _is_cancelled():
        log[-1] = "cancelled before loading whisper model"
        cancelled = True
    else:
        t_load = time.perf_counter()
        transcriber = ctx.get_transcriber()
        log[-1] = f"whisper ready ({ctx.whisper_model}, {time.perf_counter() - t_load:.1f}s)"
        yield 0.0, "\n".join(log)

        if _is_cancelled():
            cancelled = True
        else:
            for i, path in enumerate(paths):
                if _is_cancelled():
                    cancelled = True
                    break
                log.append(f"[{i + 1}/{len(paths)}] {path.name}")
                last_frac = i / len(paths)
                yield last_frac, "\n".join(log)

                result: pipeline.ProcessResult | None = None
                try:
                    for event in pipeline.stream_process_video(
                        path,
                        root,
                        cfg,
                        ctx.tables,
                        transcriber=transcriber,
                        text_embedder=ctx.text_embedder,
                        vision_embedder=ctx.vision_embedder,
                        force=force,
                        cancel_event=cancel_event,
                    ):
                        if isinstance(event, pipeline.StageProgress):
                            if event.phase == "start":
                                log.append(pipeline.format_stage_event(event))
                                last_frac = (i + (event.stage_index - 1) / event.stage_total) / len(
                                    paths
                                )
                            else:
                                log[-1] = pipeline.format_stage_event(event)
                                last_frac = (i + event.stage_index / event.stage_total) / len(paths)
                            yield last_frac, "\n".join(log)
                        else:
                            result = event
                except IngestCancelled:
                    if log and log[-1].endswith(" ..."):
                        log[-1] = f"{log[-1].removesuffix(' ...')} — cancelled"
                    log.append(f"  cancelled  {path.name}  (stopped before write)")
                    cancelled = True
                    break

                assert result is not None
                if result.ok and not result.skipped:
                    n_ok += 1
                    n_segments += result.segments_written
                    log.append(
                        f"  ok      {path.name}  ({result.segments_written} segments, "
                        f"{result.elapsed_s:.1f}s)"
                    )
                elif result.skipped:
                    n_skip += 1
                    log.append(
                        f"  skip    {path.name}  ({result.skip_reason or 'already indexed'})"
                    )
                else:
                    n_fail += 1
                    log.append(f"  FAILED  {path.name}  {result.error}")
                last_frac = (i + 1) / len(paths)
                yield last_frac, "\n".join(log)

    if n_ok > 0:
        log.append("building/checking search indexes...")
        yield (last_frac if cancelled else 0.99), "\n".join(log)
        t_idx = time.perf_counter()
        idx_status = search_mod.ensure_indexes(ctx.tables, replace=False)
        log[-1] = (
            f"  indexes: fts_text={idx_status.fts_text} "
            f"vec_text={idx_status.vec_text} vec_visual={idx_status.vec_visual} "
            f"({time.perf_counter() - t_idx:.1f}s)"
        )

    status_label = "cancelled" if cancelled else "done"
    final_frac = last_frac if cancelled else 1.0
    log.append(
        f"{status_label} — succeeded={n_ok} skipped={n_skip} failed={n_fail} "
        f"segments_written={n_segments} ({time.perf_counter() - t_batch:.1f}s)"
    )
    yield final_frac, "\n".join(log)


# -- Gradio app ---------------------------------------------------------------


def build_app(ctx: AppContext) -> Any:
    """Construct the Gradio Blocks.

    `gradio` is imported at module top because Gradio's own introspection
    calls `typing.get_type_hints()` on event handlers — if `gr` lives only
    in a function-local scope, `gr.SelectData` can't be resolved from the
    handler's `__globals__` and Gradio emits a spurious warning. Module-top
    import keeps the type annotations resolvable.
    """
    n_segments = int(ctx.tables.segments.count_rows())
    n_videos = int(ctx.tables.videos.count_rows())

    def _on_search(
        query: str,
        mode: str,
        image: Image.Image | None,
        limit: int,
        sql_filter: str,
        visual_weight: float,
    ) -> tuple[list[list[Any]], list[dict[str, Any]]]:
        try:
            return run_search(ctx, query, mode, image, limit, sql_filter, visual_weight)
        except (ValueError, RuntimeError) as exc:
            raise gr.Error(str(exc)) from exc

    def _on_select(
        raw_hits: list[dict[str, Any]] | None,
        evt: gr.SelectData,
    ) -> str | None:
        idx: Any = evt.index if evt is not None else None
        if isinstance(idx, (list, tuple)) and idx:
            idx = idx[0]
        if not isinstance(idx, int):
            return None
        return play_clip(ctx, raw_hits or [], idx)

    # -- Database tab callbacks --
    def _on_video_select(
        videos_data: Any,
        evt: gr.SelectData,
    ) -> tuple[str, list[list[Any]]]:
        """Resolve a click on the videos dataframe to (selected video_id,
        segment rows for that video)."""
        idx: Any = evt.index if evt is not None else None
        if isinstance(idx, (list, tuple)) and idx:
            idx = idx[0]
        if not isinstance(idx, int):
            return "", []
        vid = selected_video_id_from_table(videos_data, idx)
        if vid is None:
            return "", []
        segs = list_segments_for_video(ctx.tables, vid)
        return vid, [[r[c] for c in SEGMENTS_COLUMNS] for r in segs]

    def _on_refresh_db() -> tuple[str, list[list[Any]], list[list[Any]], str]:
        rows = list_videos(ctx.tables)
        videos_df = [[r[c] for c in VIDEOS_COLUMNS] for r in rows]
        return db_stats_markdown(ctx.tables, ctx.db_path), videos_df, [], ""

    def _on_delete_video(
        video_id: str, confirm: bool
    ) -> tuple[str, str, list[list[Any]], Any, Any, bool]:
        status = delete_video_action(ctx.tables, video_id, confirm=confirm)
        rows = list_videos(ctx.tables)
        stats = db_stats_markdown(ctx.tables, ctx.db_path)
        videos_df = [[r[c] for c in VIDEOS_COLUMNS] for r in rows]
        if status.startswith("deleted "):
            return status, stats, videos_df, [], "", False
        return status, stats, videos_df, gr.update(), gr.update(), confirm

    def _on_rebuild_indexes() -> tuple[str, str]:
        return (
            rebuild_indexes_action(ctx.tables),
            db_stats_markdown(ctx.tables, ctx.db_path),
        )

    # -- Ingest tab callbacks --
    ingest_cancel = threading.Event()
    ingest_lock = threading.Lock()
    ingest_running = False

    def _on_discover(root: str, include: str, exclude: str) -> list[list[Any]]:
        root_str = (root or "").strip()
        inc = tuple(p.strip() for p in (include or "").split(",") if p.strip()) or DEFAULT_INCLUDE
        exc = tuple(p.strip() for p in (exclude or "").split(",") if p.strip())
        if not root_str:
            return []
        rows = discover_for_table(Path(root_str), include=inc, exclude=exc)
        return [[r[c] for c in DISCOVER_COLUMNS] for r in rows]

    def _on_ingest(
        root: str,
        include: str,
        exclude: str,
        segment_seconds: float,
        overlap_seconds: float,
        merge_short_tail: bool,
        min_tail_seconds: float,
        sentence_snap_tolerance: float,
        frame_position: float,
        frame_jpeg_quality: int,
        frame_max_long_edge: int,
        force: bool,
    ) -> Iterator[tuple[float, str]]:
        nonlocal ingest_running
        with ingest_lock:
            ingest_running = True
            ingest_cancel.clear()
        try:
            root_str = (root or "").strip()
            if not root_str:
                yield 1.0, "no path provided"
                return
            inc = (
                tuple(p.strip() for p in (include or "").split(",") if p.strip()) or DEFAULT_INCLUDE
            )
            exc = tuple(p.strip() for p in (exclude or "").split(",") if p.strip())
            yield from run_ingest_streaming(
                ctx,
                Path(root_str),
                segment_seconds=segment_seconds,
                overlap_seconds=overlap_seconds,
                merge_short_tail=merge_short_tail,
                min_tail_seconds=min_tail_seconds,
                sentence_snap_tolerance=sentence_snap_tolerance,
                frame_position=frame_position,
                frame_jpeg_quality=frame_jpeg_quality,
                frame_max_long_edge=frame_max_long_edge,
                include=inc,
                exclude=exc,
                force=force,
                cancel_event=ingest_cancel,
            )
        finally:
            with ingest_lock:
                ingest_running = False

    def _on_cancel() -> None:
        with ingest_lock:
            active = ingest_running
            if active:
                ingest_cancel.set()
        if active:
            gr.Info("Cancelling ingest…")
        else:
            gr.Info("No ingest is currently running.")

    # Theme and css moved from Blocks() to launch() in Gradio 6.x — see `launch`,
    # which hides the footer there.
    with gr.Blocks(title="lance-video") as demo:
        gr.Markdown(
            f"# 🎞️ lance-video\n"
            f"_{n_videos} video(s), {n_segments} segments at app start — "
            f"LanceDB search at runtime, ingest available via the Ingest tab._"
        )

        with gr.Tabs():
            # =========================== SEARCH ===========================
            with gr.Tab("Search"):
                if n_videos == 0:
                    gr.Markdown(
                        "> **No videos indexed yet.** Search will return nothing "
                        "until you build the store — head to the **Ingest** tab, "
                        "point it at a videos directory, and run ingest."
                    )
                with gr.Row():
                    with gr.Column(scale=2):
                        query_in = gr.Textbox(
                            label="Query",
                            placeholder="e.g. artificial intelligence",
                            lines=1,
                        )
                        mode_in = gr.Radio(
                            list(ALLOWED_MODES),
                            value="text",
                            label="Mode",
                            info=(
                                "text = hybrid e5+FTS · visual = SigLIP cross-modal · "
                                "multi = RRF blend"
                            ),
                        )
                        with gr.Row():
                            limit_in = gr.Slider(1, 30, value=10, step=1, label="Limit")
                            visual_weight_in = gr.Slider(
                                0.0, 1.0, value=0.4, step=0.05, label="Visual weight (multi)"
                            )
                        image_in = gr.Image(
                            label="Query image (visual mode, optional)",
                            type="pil",
                            height=200,
                        )
                        filter_in = gr.Textbox(
                            label="SQL filter (optional)",
                            placeholder="start_s >= 60",
                        )
                        search_btn = gr.Button("Search", variant="primary")
                    with gr.Column(scale=3):
                        video = gr.Video(
                            label="Selected clip",
                            height=320,
                            autoplay=True,
                        )
                        results_table = gr.Dataframe(
                            headers=SEARCH_RESULT_COLUMNS,
                            label="Results · click a row to play the clip",
                            interactive=False,
                            wrap=True,
                        )

                raw_hits_state = gr.State([])

                search_btn.click(
                    fn=_on_search,
                    inputs=[
                        query_in,
                        mode_in,
                        image_in,
                        limit_in,
                        filter_in,
                        visual_weight_in,
                    ],
                    outputs=[results_table, raw_hits_state],
                )
                query_in.submit(
                    fn=_on_search,
                    inputs=[
                        query_in,
                        mode_in,
                        image_in,
                        limit_in,
                        filter_in,
                        visual_weight_in,
                    ],
                    outputs=[results_table, raw_hits_state],
                )
                results_table.select(
                    fn=_on_select,
                    inputs=[raw_hits_state],
                    outputs=[video],
                )

            # =========================== INGEST ===========================
            with gr.Tab("Ingest"):
                gr.Markdown(
                    "Walk a directory, run the full pipeline (transcribe → segment → "
                    "embed → write to LanceDB). Cancel stops cleanly mid-run before writing "
                    "the in-flight video while keeping already-finished videos indexed."
                )
                ingest_root = gr.Textbox(
                    label="Videos directory",
                    value="./videos",
                    placeholder="./videos",
                    lines=1,
                )
                with gr.Row():
                    include_in = gr.Textbox(
                        label="Include globs",
                        value=",".join(DEFAULT_INCLUDE),
                    )
                    exclude_in = gr.Textbox(
                        label="Exclude globs",
                        value="",
                    )
                discover_btn = gr.Button("Discover")
                discover_table = gr.Dataframe(
                    headers=DISCOVER_COLUMNS,
                    label="Discovered files (preview)",
                    interactive=False,
                    wrap=True,
                )

                with gr.Accordion("Segmentation", open=True):
                    with gr.Row():
                        segment_seconds_in = gr.Slider(
                            1.0, 120.0, value=30.0, step=1.0, label="segment_seconds"
                        )
                        overlap_seconds_in = gr.Slider(
                            0.0, 30.0, value=0.0, step=0.5, label="overlap_seconds"
                        )
                    with gr.Row():
                        merge_short_tail_in = gr.Checkbox(value=True, label="merge_short_tail")
                        min_tail_seconds_in = gr.Slider(
                            0.0, 30.0, value=5.0, step=0.5, label="min_tail_seconds"
                        )
                        sentence_snap_in = gr.Slider(
                            0.0,
                            5.0,
                            value=0.0,
                            step=0.1,
                            label="sentence_snap_tolerance_s",
                        )

                with gr.Accordion("Frame sampling", open=False), gr.Row():
                    frame_position_in = gr.Slider(0.0, 1.0, value=0.5, step=0.05, label="position")
                    jpeg_quality_in = gr.Slider(1, 100, value=85, step=1, label="jpeg_quality")
                    max_edge_in = gr.Slider(64, 1024, value=512, step=32, label="max_long_edge")

                force_in = gr.Checkbox(value=False, label="--force (re-ingest if already indexed)")

                with gr.Row():
                    run_btn = gr.Button("Run ingest", variant="primary")
                    cancel_btn = gr.Button("Cancel", variant="stop")

                progress_out = gr.Slider(
                    0.0,
                    1.0,
                    value=0.0,
                    step=0.001,
                    label="Progress",
                    interactive=False,
                )
                log_out = gr.Textbox(
                    label="Log",
                    lines=18,
                    max_lines=30,
                    interactive=False,
                    autoscroll=True,
                )

                discover_btn.click(
                    fn=_on_discover,
                    inputs=[ingest_root, include_in, exclude_in],
                    outputs=[discover_table],
                )

                run_btn.click(
                    fn=_on_ingest,
                    inputs=[
                        ingest_root,
                        include_in,
                        exclude_in,
                        segment_seconds_in,
                        overlap_seconds_in,
                        merge_short_tail_in,
                        min_tail_seconds_in,
                        sentence_snap_in,
                        frame_position_in,
                        jpeg_quality_in,
                        max_edge_in,
                        force_in,
                    ],
                    outputs=[progress_out, log_out],
                )
                cancel_btn.click(
                    fn=_on_cancel,
                    inputs=None,
                    outputs=None,
                    concurrency_limit=None,
                    show_progress="hidden",
                )

            # ========================== DATABASE ==========================
            with gr.Tab("Database") as database_tab:
                with gr.Row():
                    refresh_btn = gr.Button("Refresh")
                    reindex_btn = gr.Button("Rebuild indexes")
                stats_md = gr.Markdown(db_stats_markdown(ctx.tables, ctx.db_path))
                reindex_status = gr.Textbox(label="Reindex status", lines=4, interactive=False)

                initial_videos_rows = list_videos(ctx.tables)
                videos_table = gr.Dataframe(
                    value=[[r[c] for c in VIDEOS_COLUMNS] for r in initial_videos_rows],
                    headers=VIDEOS_COLUMNS,
                    label="Videos · click a row to drill in",
                    interactive=False,
                    wrap=True,
                )
                selected_vid = gr.Textbox(label="Selected video_id", interactive=False)
                segments_table = gr.Dataframe(
                    headers=SEGMENTS_COLUMNS,
                    label="Segments for selected video",
                    interactive=False,
                    wrap=True,
                )

                with gr.Accordion("Danger zone", open=False):
                    confirm_delete = gr.Checkbox(
                        value=False,
                        label=(
                            "I understand this will permanently delete the "
                            "selected video and its segments"
                        ),
                    )
                    delete_btn = gr.Button("Delete selected video", variant="stop")
                    delete_status = gr.Textbox(label="Delete status", interactive=False)

                database_tab.select(
                    fn=_on_refresh_db,
                    outputs=[stats_md, videos_table, segments_table, selected_vid],
                )
                refresh_btn.click(
                    fn=_on_refresh_db,
                    outputs=[stats_md, videos_table, segments_table, selected_vid],
                )
                videos_table.select(
                    fn=_on_video_select,
                    inputs=[videos_table],
                    outputs=[selected_vid, segments_table],
                )
                delete_btn.click(
                    fn=_on_delete_video,
                    inputs=[selected_vid, confirm_delete],
                    outputs=[
                        delete_status,
                        stats_md,
                        videos_table,
                        segments_table,
                        selected_vid,
                        confirm_delete,
                    ],
                )
                reindex_btn.click(
                    fn=_on_rebuild_indexes,
                    outputs=[reindex_status, stats_md],
                )

            # =========================== GUIDE ============================
            with gr.Tab("Guide"):
                gr.Markdown(guide_markdown())

    return demo


APP_CSS = "footer { display: none !important; }\n.dark { --color-accent: #a1a1aa; }\n"


def build_theme() -> gr.themes.Base:
    """Restrained neutral theme matching the lance-video dark/light palette.

    Avoids the saturated purple label badges and controls of `gr.themes.Soft()`.
    """
    return gr.themes.Base(
        primary_hue=gr.themes.colors.zinc,
        secondary_hue=gr.themes.colors.zinc,
        neutral_hue=gr.themes.colors.zinc,
        spacing_size=gr.themes.sizes.spacing_md,
        radius_size=gr.themes.sizes.radius_sm,
        text_size=gr.themes.sizes.text_md,
        font=(
            "ui-sans-serif",
            "system-ui",
            "-apple-system",
            "Segoe UI",
            "Roboto",
            "sans-serif",
        ),
        font_mono=(
            "ui-monospace",
            "SFMono-Regular",
            "Menlo",
            "Consolas",
            "monospace",
        ),
    ).set(
        # Surfaces & borders
        body_background_fill="#ffffff",
        body_background_fill_dark="#1b1b1d",
        background_fill_primary="#ffffff",
        background_fill_primary_dark="#1b1b1d",
        background_fill_secondary="#fafafa",
        background_fill_secondary_dark="#222225",
        block_background_fill="#ffffff",
        block_background_fill_dark="#222225",
        block_border_color="#e4e4e7",
        block_border_color_dark="#323236",
        block_border_width="1px",
        block_shadow="none",
        border_color_primary="#e4e4e7",
        border_color_primary_dark="#323236",
        border_color_accent="#d4d4d8",
        border_color_accent_dark="#52525b",
        # Typography & plain labels (no colored pills)
        body_text_color="#18181b",
        body_text_color_dark="#e8e8e6",
        body_text_color_subdued="#71717a",
        body_text_color_subdued_dark="#9e9e9e",
        block_title_background_fill="none",
        block_title_background_fill_dark="none",
        block_title_border_width="0px",
        block_title_text_color="#52525b",
        block_title_text_color_dark="#b5b5b8",
        block_title_text_weight="500",
        block_label_background_fill="#fafafa",
        block_label_background_fill_dark="#222225",
        block_label_border_color="#e4e4e7",
        block_label_border_color_dark="#323236",
        block_label_text_color="#52525b",
        block_label_text_color_dark="#a1a1aa",
        # Inputs & sliders
        input_background_fill="#ffffff",
        input_background_fill_dark="#18181b",
        input_border_color="#d4d4d8",
        input_border_color_dark="#3a3a40",
        input_border_color_focus="#71717a",
        input_border_color_focus_dark="#a1a1aa",
        input_border_width="1px",
        color_accent="#52525b",
        color_accent_soft="#f4f4f5",
        color_accent_soft_dark="#2e2e33",
        slider_color="#3f3f46",
        slider_color_dark="#a1a1aa",
        # Buttons (high-contrast neutral primary, hairline secondary, muted stop)
        button_border_width="1px",
        button_primary_background_fill="#18181b",
        button_primary_background_fill_dark="#e8e8e6",
        button_primary_background_fill_hover="#27272a",
        button_primary_background_fill_hover_dark="#ffffff",
        button_primary_border_color="#18181b",
        button_primary_border_color_dark="#e8e8e6",
        button_primary_border_color_hover="#27272a",
        button_primary_border_color_hover_dark="#ffffff",
        button_primary_text_color="#ffffff",
        button_primary_text_color_dark="#18181b",
        button_secondary_background_fill="#f4f4f5",
        button_secondary_background_fill_dark="#2a2a2e",
        button_secondary_background_fill_hover="#e4e4e7",
        button_secondary_background_fill_hover_dark="#34343a",
        button_secondary_border_color="#d4d4d8",
        button_secondary_border_color_dark="#3f3f46",
        button_secondary_border_color_hover="#a1a1aa",
        button_secondary_border_color_hover_dark="#52525b",
        button_secondary_text_color="#18181b",
        button_secondary_text_color_dark="#e8e8e6",
        button_cancel_background_fill="#fef2f2",
        button_cancel_background_fill_dark="#2c1d1f",
        button_cancel_background_fill_hover="#fee2e2",
        button_cancel_background_fill_hover_dark="#3b2326",
        button_cancel_border_color="#fecaca",
        button_cancel_border_color_dark="#5c2b2f",
        button_cancel_border_color_hover="#fca5a5",
        button_cancel_border_color_hover_dark="#7f363c",
        button_cancel_text_color="#991b1b",
        button_cancel_text_color_dark="#fca5a5",
        # Radios & checkboxes (keep selected dark fill medium-dark so white check/dot stays legible)
        checkbox_background_color="#ffffff",
        checkbox_background_color_dark="#18181b",
        checkbox_background_color_selected="#18181b",
        checkbox_background_color_selected_dark="#52525b",
        checkbox_border_color="#d4d4d8",
        checkbox_border_color_dark="#3f3f46",
        checkbox_border_color_selected="#18181b",
        checkbox_border_color_selected_dark="#71717a",
        checkbox_label_background_fill="#ffffff",
        checkbox_label_background_fill_dark="#18181b",
        checkbox_label_background_fill_hover="#f4f4f5",
        checkbox_label_background_fill_hover_dark="#2a2a2e",
        checkbox_label_background_fill_selected="#18181b",
        checkbox_label_background_fill_selected_dark="#34343a",
        checkbox_label_border_color="#d4d4d8",
        checkbox_label_border_color_dark="#3f3f46",
        checkbox_label_border_color_selected="#18181b",
        checkbox_label_border_color_selected_dark="#71717a",
        checkbox_label_text_color="#18181b",
        checkbox_label_text_color_dark="#d4d4d8",
        checkbox_label_text_color_selected="#ffffff",
        checkbox_label_text_color_selected_dark="#ffffff",
        # Tables
        table_border_color="#e4e4e7",
        table_border_color_dark="#323236",
        table_even_background_fill="#ffffff",
        table_even_background_fill_dark="#1b1b1d",
        table_odd_background_fill="#fafafa",
        table_odd_background_fill_dark="#222225",
        table_row_focus="#f4f4f5",
        table_row_focus_dark="#2e2e33",
    )


def launch(
    db_path: Path | str,
    *,
    host: str = "127.0.0.1",
    port: int = 7860,
    device: str = "auto",
    share: bool = False,
) -> None:
    """Build the context, build the Gradio app, and start the server."""
    ctx = build_context(db_path, device=device)
    demo = build_app(ctx)
    demo.launch(
        server_name=host,
        server_port=port,
        share=share,
        # Hide Gradio's footer: both "Use via API" and "Built with Gradio ·
        # Settings" live inside the single <footer> element.
        css=APP_CSS,
        theme=build_theme(),
    )


if __name__ == "__main__":  # pragma: no cover - convenience entrypoint
    launch(Path("./lance-video.db"))
