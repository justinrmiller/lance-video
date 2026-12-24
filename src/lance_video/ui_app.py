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
import re
import tempfile
import threading
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, get_args

import gradio as gr
from PIL import Image

from lance_video import discovery, mindmap, pipeline, scene_cards, schema, store, vlm_server
from lance_video import search as search_mod
from lance_video.config import (
    DEFAULT_INCLUDE,
    MAX_FRAMES_PER_SEGMENT,
    Config,
    FrameSamplingConfig,
    SegmentationConfig,
    SegmentStrategy,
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
from lance_video.vlm import DEFAULT_VLM_MODEL, DEFAULT_VLM_URL, LocalVLM, VLMError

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


SEARCH_RESULT_COLUMNS = ["#", "score", "title", "time", "text", "video"]


def segment_details(title: str, summary: str, when: str) -> str:
    """Markdown shown next to the player for the segment being played."""
    heading = f"**{title}** · {when}" if title else when
    return f"{heading}\n\n{summary}" if summary else heading


def _plain(text: str) -> str:
    """Escape what Markdown would treat as formatting."""
    return re.sub(r"([\\`*_\[\]<>#|~])", r"\\\1", text)


def card_markdown(card: store.SceneCard | None) -> str:
    """A scene card for the details next to a player; empty without a card."""
    if card is None:
        return ""
    labels = [card.kind, card.place, card.setting, card.time_of_day, card.mood]
    lines = [
        ("Scene", " · ".join(x for x in labels if x != "unclear")),
        ("People", "; ".join(card.people)),
        ("Actions", ", ".join(card.actions)),
        ("Objects", ", ".join(card.objects)),
        ("Topics", ", ".join(card.topics)),
        ("On screen", " / ".join(card.screen_text)),
    ]
    listed = "\n".join(f"- **{name}:** {_plain(value)}" for name, value in lines if value)
    return f"**What is seen**\n\n{_plain(card.description)}\n\n{listed}"


def _result_row(rank: int, hit: search_mod.SearchHit) -> list[Any]:
    """One results-table row: rank, score, title, time range, text snippet, video name."""
    video = mindmap.display_name(hit.relative_path or hit.video_id)
    snippet = (hit.text or "").strip().replace("\n", " ")
    if len(snippet) > 90:
        snippet = snippet[:87] + "..."
    when = hit.time_range()
    if hit.frame_t_s is not None:
        when += f" (frame {search_mod.format_timestamp(hit.frame_t_s)})"
    return [rank, round(hit.score, 3), hit.title, when, snippet, video]


def run_search(
    ctx: AppContext,
    query: str,
    mode: str,
    image: Image.Image | None,
    limit: int,
    sql_filter: str,
    visual_weight: float,
    card_filter: str | None = None,
) -> tuple[list[list[Any]], list[search_mod.SearchHit]]:
    """Execute a search, return `(table_rows, raw_hits)`.

    `table_rows` is a list of `[#, score, title, time, text, video]` rows for the
    results `gr.Dataframe` (columns `SEARCH_RESULT_COLUMNS`). `raw_hits` is a
    parallel list of `SearchHit`s the UI stashes in a `gr.State` so a later row-click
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
            ctx.tables,
            ctx.text_embedder,
            query_text,
            limit=n,
            sql_filter=sql,
            card_filter=card_filter,
        )
    elif mode_clean == "visual":
        if image is not None:
            hits = search_mod.search_visual(
                ctx.tables,
                ctx.vision_embedder,
                image=image,
                limit=n,
                sql_filter=sql,
                card_filter=card_filter,
            )
        elif query_text:
            hits = search_mod.search_visual(
                ctx.tables,
                ctx.vision_embedder,
                query=query_text,
                limit=n,
                sql_filter=sql,
                card_filter=card_filter,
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
            card_filter=card_filter,
        )

    rows: list[list[Any]] = []
    for rank, hit in enumerate(hits, start=1):
        rows.append(_result_row(rank, hit))
    return rows, hits


# -- clip playback ------------------------------------------------------------


def play_clip(
    ctx: AppContext,
    raw_hits: list[search_mod.SearchHit],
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
    return _segment_blob_to_tempfile(
        ctx.tables, raw_hits[selected_index].segment_id, "clip_bytes", ".mp4"
    )


def _segment_blob_to_tempfile(
    tables: store.StoreTables, segment_id: str, column: str, suffix: str
) -> str | None:
    """Write one segment's blob to a tempfile and return its path, or `None`
    if the segment or its blob is missing."""
    try:
        data = store.read_segment_blob(tables, segment_id, column)
    except KeyError:
        logger.warning("no %s for %s", column, segment_id)
        return None
    if not data:
        logger.warning("empty %s for %s", column, segment_id)
        return None

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        return tmp.name


# -- database view ------------------------------------------------------------

VIDEOS_COLUMNS = [
    "video_id",
    "relative_path",
    "segments",
    "cards",
    "segmented_by",
    "duration_s",
    "fps",
    "width",
    "height",
    "size_mb",
]
SEGMENTS_COLUMNS = ["idx", "time", "length_s", "title", "summary", "text"]


@dataclass(frozen=True)
class VideoSummary:
    """One row of the Videos table; `VIDEOS_COLUMNS` names these fields."""

    video_id: str
    relative_path: str
    duration_s: float
    fps: float
    width: int
    height: int
    size_mb: float
    segmented_by: str
    segments: int
    cards: int


@dataclass(frozen=True)
class SegmentSummary:
    """One row of the Segments table; `SEGMENTS_COLUMNS` names these fields."""

    idx: int
    time: str
    length_s: int
    title: str
    summary: str
    text: str


def _table_rows(items: Iterable[Any], columns: list[str]) -> list[list[Any]]:
    """Flatten dataclasses to the plain `gr.Dataframe` rows named by `columns`."""
    return [[getattr(item, c) for c in columns] for item in items]


CLIP_LABEL = "Clip"
NO_MIND_MAP = (
    "_No mind map yet. Start the local model, then click **Build mind map**. The video must have "
    "been ingested with `semantic` segmentation._"
)
KEYFRAME_LABEL = "Keyframe"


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


def _segmented_by(segment_seconds: float) -> str:
    # Semantic segments have no set length, so ingest stores 0 for them.
    return f"fixed, {segment_seconds:g} s" if segment_seconds > 0 else "semantic"


def list_videos(tables: store.StoreTables) -> list[VideoSummary]:
    """All rows from the `videos` table, augmented with each video's segment
    count. Used by the Database tab's top dataframe."""
    n_videos = int(tables.videos.count_rows())
    if n_videos == 0:
        return []
    rows = tables.videos.search().limit(n_videos).to_arrow().to_pylist()
    out: list[VideoSummary] = []
    for r in rows:
        n_segs = store.count_segments_for_video(tables, str(r["video_id"]))
        size_bytes = int(r.get("size_bytes") or 0)
        out.append(
            VideoSummary(
                video_id=str(r["video_id"]),
                relative_path=str(r.get("relative_path") or ""),
                duration_s=round(float(r.get("duration_s") or 0.0), 2),
                fps=round(float(r.get("fps") or 0.0), 2),
                width=int(r.get("width") or 0),
                height=int(r.get("height") or 0),
                size_mb=round(size_bytes / (1024 * 1024), 2),
                segmented_by=_segmented_by(float(r.get("segment_seconds") or 0.0)),
                segments=n_segs,
                cards=store.count_cards_for_video(tables, str(r["video_id"])),
            )
        )
    out.sort(key=lambda v: (v.relative_path, v.video_id))
    return out


def list_segments_for_video(
    tables: store.StoreTables,
    video_id: str,
) -> list[SegmentSummary]:
    """Lightweight segment rows for the Database tab's drill-down dataframe.
    Embeddings and blob descriptors are intentionally dropped."""
    rows = store.get_segments_for_video(tables, video_id)
    topics = store.get_topics(tables, [video_id]).get(video_id, [])
    out: list[SegmentSummary] = []
    for r in sorted(rows, key=lambda r: int(r["idx"])):
        idx, start_s, end_s = int(r["idx"]), float(r["start_s"]), float(r["end_s"])
        topic = topics[idx] if idx < len(topics) else store.Topic("", "")
        out.append(
            SegmentSummary(
                idx=idx,
                time=search_mod.format_time_range(start_s, end_s),
                length_s=round(end_s - start_s),
                title=topic.title,
                summary=topic.summary,
                text=str(r.get("text") or "")[:160],
            )
        )
    return out


@cache
def _keyframe_dir() -> tempfile.TemporaryDirectory[str]:
    """Process-wide scratch directory for gallery thumbnails, removed at exit.
    Filenames are per segment, so browsing back and forth doesn't pile up files."""
    return tempfile.TemporaryDirectory(prefix="lance-video-keyframes-")


@dataclass(frozen=True)
class GalleryFrame:
    """One thumbnail in the Database tab's keyframe gallery."""

    segment_id: str
    path: str
    caption: str


@dataclass(frozen=True)
class SegmentMedia:
    """Playable files for one segment; a path is `None` if its blob is missing."""

    clip_path: str | None
    keyframe_path: str | None


def keyframe_gallery(tables: store.StoreTables, video_id: str) -> list[GalleryFrame]:
    """Every sampled frame of one video for the Database tab, in time order."""
    frames: list[GalleryFrame] = []
    for kf in store.read_video_keyframes(tables, video_id):
        path = Path(_keyframe_dir().name) / f"{kf.segment_id.replace(':', '_')}_{kf.t_s:.3f}.jpg"
        path.write_bytes(kf.jpeg)
        frames.append(
            GalleryFrame(
                segment_id=kf.segment_id,
                path=str(path),
                caption=f"#{kf.idx} · {search_mod.format_timestamp(kf.t_s)}",
            )
        )
    return frames


def segment_media(tables: store.StoreTables, segment_id: str) -> SegmentMedia:
    """Extract one segment's clip and keyframe to tempfiles."""
    return SegmentMedia(
        clip_path=_segment_blob_to_tempfile(tables, segment_id, "clip_bytes", ".mp4"),
        keyframe_path=_segment_blob_to_tempfile(tables, segment_id, "keyframe_jpeg", ".jpg"),
    )


def _local_model() -> str:
    try:
        name = vlm_server.model_name()
    except vlm_server.ServerStartError as exc:
        return str(exc)
    return f"`{name}`" if name else "(no Qwen 4 GGUF found on this machine)"


def db_stats_markdown(tables: store.StoreTables, db_path: Path | str | None = None) -> str:
    """One-shot Markdown summary for the Database tab header."""
    info = search_mod.db_info(tables, db_path=db_path)
    indices = "\n".join(f"  - {n}" for n in info.segment_indexes) or "  _(none built)_"
    return (
        f"**db**: `{info.db_path}`\n\n"
        f"- videos: **{info.videos}** ({info.semantic_videos} cut by `semantic`)\n"
        f"- segments: **{info.segments}**\n"
        f"- frames: **{info.frames}**\n"
        f"- mind maps: **{info.mind_maps}**\n"
        f"- scene cards: **{info.scene_cards}**\n"
        f"- text embed model: `{info.text_embed_model or '(not set)'}`\n"
        f"- vision embed model: `{info.vision_embed_model or '(not set)'}`\n"
        f"- local model for `semantic` cuts, scene cards and mind maps: {_local_model()}\n\n"
        f"**segment indexes**\n{indices}"
    )


def schema_markdown(tables: store.StoreTables) -> str:
    """Every table in the store and what its columns hold, for the Database tab."""
    parts = []
    for table in (
        tables.videos,
        tables.segments,
        tables.frames,
        tables.timelines,
        tables.mind_maps,
        tables.scene_cards,
        tables.metadata,
    ):
        notes = schema.COLUMN_NOTES[table.name]
        rows = "\n".join(
            f"| `{field.name}` | {schema.describe_type(field.type)} | {notes.get(field.name, '')} |"
            for field in table.schema
        )
        parts.append(
            f"#### `{table.name}`\n{schema.TABLE_NOTES[table.name]}\n\n"
            f"| column | type | what it holds |\n|---|---|---|\n{rows}"
        )
    return "\n\n".join(parts)


def guide_markdown() -> str:
    """Plain-language reference for the Guide tab explaining each tab."""
    return (
        "## How this app works\n\n"
        "Every tab reads from and writes to the same LanceDB store (a local folder or an "
        "`s3://` URI). Add videos in **Ingest**, query them in **Search**, inspect or clean "
        "up the store in **Database**, and come back to **Guide** whenever you want a quick "
        "reminder of what a control does.\n\n"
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
        "  - `segment_by` — `semantic` has a local model (such as Qwen 4) cut where the subject "
        "or scene changes, however long that takes, and title each part. It uses "
        "the model server at `vlm_url`, and starts `llama-server` if none is running and a "
        "Qwen 4 model is on this machine. `fixed` cuts at equal "
        "lengths and needs no model. Only the options for the selected one are shown.\n"
        "- **Options for `semantic`**:\n"
        "  - `describe_pictures` — the model also looks at each shot. Slower, "
        "but films need it.\n"
        "  - `vlm_url` / `vlm_model` — the model server's address, and which model to ask for "
        "(only `mlx-vlm` needs the second).\n"
        "- **Options for `fixed`**:\n"
        "  - `segment_seconds` — clip length.\n"
        "  - `overlap_seconds` — how much neighboring clips overlap (must be smaller than "
        "`segment_seconds`).\n"
        "  - `merge_short_tail` / `min_tail_seconds` — folds a short trailing clip into the "
        "previous clip when the tail is shorter than `min_tail_seconds`.\n"
        "  - `sentence_snap_tolerance_s` — shifts window edges to nearby sentence endings "
        "within this many seconds (`0` disables snapping).\n"
        "- **Frame sampling**: `frames_per_segment` sets how many frames of each clip are "
        "stored and visually indexed. `1` takes a single frame at `position` (`0.0` start to "
        "`1.0` end); higher values spread them evenly, so visual search also finds things "
        "shown only briefly. `jpeg_quality` and `max_long_edge` control their size.\n"
        "- **`--force`**: Videos already in the store are skipped unless the segmentation type, "
        "`frames_per_segment` or (for `fixed`) the length or overlap changed. Tick this to "
        "redo them anyway, such as after replacing a file or changing any other option (it "
        "also overrides the embedding-model mismatch guard).\n"
        "- **Run ingest / Cancel**: Processes videos one at a time, streaming progress and "
        "per-stage logs as each step starts and finishes. Whisper loads lazily on the first "
        "ingest (the search embedders load at app start), and search indexes are ensured "
        "automatically afterward. **Cancel** stops cleanly mid-run before writing the "
        "in-flight video while keeping already-finished videos indexed.\n\n"
        "---\n\n"
        "### Search\n"
        "Find matching clips by what was said, what is on screen, or both.\n\n"
        "- **Query**: Type a spoken phrase (for `text` or `multi`) or describe a visual scene "
        "(for `visual` or `multi`).\n"
        "- **Mode**:\n"
        "  - `text` — searches transcripts, and scene cards where there are any, "
        "using both meaning (e5 embeddings) and exact words "
        "(BM25 full-text search), combined with reciprocal-rank fusion (RRF). Falls back to "
        "embeddings alone if no FTS index exists yet.\n"
        "  - `visual` — ranks clips by their best-matching sampled frame using SigLIP 2 "
        "from either a text description or an uploaded reference image, and shows when that "
        "frame occurs.\n"
        "  - `multi` — runs both e5 transcript search and SigLIP 2 visual search and blends "
        "their rankings using **Visual weight**.\n"
        "- **Limit**: Maximum number of results to return.\n"
        "- **Visual weight (multi)**: `0.0` uses only transcript similarity, `1.0` uses only "
        "visual similarity, and the default `0.4` leans slightly toward speech.\n"
        "- **Query image**: Optional reference image for `visual` mode. If an image is "
        "present, it takes precedence over the text box in `visual` mode.\n"
        "- **SQL filter**: Optional LanceDB `WHERE` clause applied before ranking, such as "
        "`start_s >= 60` or `idx >= 3`.\n"
        "- **Scene card filters**: Keep only segments whose scene card has this kind, mood, "
        "setting, time of day or place. Segments without a card are left out.\n"
        "- **Results & playback**: Matching clips appear in the table below the video player. "
        "Click any row to play that segment's stored clip, with its title and summary underneath "
        "if it was cut by `semantic`.\n\n"
        "---\n\n"
        "### Mind map\n"
        "See what a whole video is about. The video sits in the middle, its main themes branch "
        "off it, and each theme leads to the parts about it, even when they are far apart.\n\n"
        "- Click a **part** to play its clip and read its summary, or a **theme** to read what "
        "the video says about it.\n"
        "- `semantic` ingests make the map automatically. **Build mind map** makes or remakes it "
        "using the model server set in the **Ingest** tab.\n\n"
        "---\n\n"
        "### Database\n"
        "Inspect what is stored and run maintenance actions. This tab refreshes automatically "
        "when you open it.\n\n"
        "- **Summary & Refresh**: Shows the DB path, row counts, the embedding models the "
        "store was built with, the local model that `semantic` ingests would use now, and built "
        "segment indexes. Click **Refresh** to reload "
        "manually.\n"
        "- **Schema**: Every table in the store, its columns and what they hold.\n"
        "- **Rebuild indexes**: Drops and rebuilds the full-text index on `text`, plus IVF "
        "vector indexes on both embedding columns once the store has at least 256 segments.\n"
        "- **Videos table**: Click any video row to load its segments and keyframes below. "
        "`segmented_by` shows how it was cut, and `cards` how many segments have a scene card.\n"
        "- **Scene cards**: **Analyze** has the local model describe what each segment shows, for "
        "the selected video or all of them. `text` and `multi` searches then look at the cards, "
        "and the card appears under the player. Cancel stops after the current segment, and "
        "analyzing again continues from there.\n"
        "- **Segments & Keyframes**: The segments are listed in order with their titles and "
        "summaries, like chapters. Click a segment row or a frame to play that segment's "
        "stored clip next to its full keyframe.\n"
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
        f"  - vec_visual_embed:   {status.vec_visual}\n"
        f"  - vec_frames:         {status.vec_frames}\n"
        f"  - fts_cards:          {status.fts_cards}\n"
        f"  - vec_cards:          {status.vec_cards}"
    )


# -- ingest view --------------------------------------------------------------

DISCOVER_COLUMNS = ["name", "relative_path", "size_mb"]


@dataclass(frozen=True)
class DiscoveredFile:
    """One row of the Ingest preview table; `DISCOVER_COLUMNS` names these fields."""

    name: str
    relative_path: str
    size_mb: float


@dataclass(frozen=True)
class IngestProgress:
    """An update from an ingest or an analysis: fraction done and the full log so far."""

    fraction: float
    log: str


def discover_for_table(
    root: Path,
    *,
    include: tuple[str, ...] = DEFAULT_INCLUDE,
    exclude: tuple[str, ...] = (),
) -> list[DiscoveredFile]:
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
    out: list[DiscoveredFile] = []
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
            DiscoveredFile(
                name=path.name,
                relative_path=rel,
                size_mb=round(size / (1024 * 1024), 2),
            )
        )
    return out


def _build_ingest_config(
    *,
    segment_by: SegmentStrategy = "semantic",
    describe_pictures: bool = True,
    vlm_url: str = DEFAULT_VLM_URL,
    vlm_model: str = DEFAULT_VLM_MODEL,
    segment_seconds: float,
    overlap_seconds: float,
    merge_short_tail: bool,
    min_tail_seconds: float = 5.0,
    sentence_snap_tolerance: float,
    frame_position: float,
    frames_per_segment: int = 1,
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
            strategy=segment_by,
            describe_pictures=describe_pictures,
            segment_seconds=segment_seconds,
            overlap_seconds=overlap_seconds,
            merge_short_tail=merge_short_tail,
            min_tail_seconds=min_tail_seconds,
            sentence_snap_tolerance_seconds=sentence_snap_tolerance,
        ),
        frames=FrameSamplingConfig(
            position=frame_position,
            frames_per_segment=frames_per_segment,
            jpeg_quality=frame_jpeg_quality,
            max_long_edge=frame_max_long_edge,
        ),
        whisper_model=whisper_model,
        text_embed_model=text_model,
        vision_embed_model=vision_model,
        vlm_url=vlm_url,
        vlm_model=vlm_model,
        device=device,
        include=include,
        exclude=exclude,
    )


def run_ingest_streaming(
    ctx: AppContext,
    root: Path,
    *,
    segment_by: SegmentStrategy = "semantic",
    describe_pictures: bool = True,
    vlm_url: str = DEFAULT_VLM_URL,
    vlm_model: str = DEFAULT_VLM_MODEL,
    segment_seconds: float = 30.0,
    overlap_seconds: float = 0.0,
    merge_short_tail: bool = True,
    min_tail_seconds: float = 5.0,
    sentence_snap_tolerance: float = 0.0,
    frame_position: float = 0.5,
    frames_per_segment: int = 1,
    frame_jpeg_quality: int = 85,
    frame_max_long_edge: int = 512,
    include: tuple[str, ...] = DEFAULT_INCLUDE,
    exclude: tuple[str, ...] = (),
    force: bool = False,
    cancel_event: threading.Event | None = None,
) -> Iterator[IngestProgress]:
    """Yield an `IngestProgress` throughout an ingest run.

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
        yield IngestProgress(1.0, "no path provided")
        return
    root = Path(s)
    if not root.exists():
        yield IngestProgress(1.0, f"path does not exist: {root}")
        return

    try:
        cfg = _build_ingest_config(
            segment_by=segment_by,
            describe_pictures=describe_pictures,
            vlm_url=vlm_url,
            vlm_model=vlm_model,
            segment_seconds=segment_seconds,
            overlap_seconds=overlap_seconds,
            merge_short_tail=merge_short_tail,
            min_tail_seconds=min_tail_seconds,
            sentence_snap_tolerance=sentence_snap_tolerance,
            frame_position=frame_position,
            frames_per_segment=frames_per_segment,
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
        yield IngestProgress(1.0, f"invalid config: {exc}")
        return

    paths = discovery.walk(root, include=cfg.include, exclude=cfg.exclude)
    if not paths:
        yield IngestProgress(1.0, f"no videos matched under {root}")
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
        yield IngestProgress(1.0, f"ingest aborted: {exc}")
        return

    def _is_cancelled() -> bool:
        return cancel_event is not None and cancel_event.is_set()

    t_batch = time.perf_counter()
    log: list[str] = [
        f"discovered {len(paths)} video(s) under {root}",
        f"config: segment_by={cfg.segmentation.strategy} vlm={cfg.vlm_url} "
        f"segment={cfg.segmentation.segment_seconds}s "
        f"overlap={cfg.segmentation.overlap_seconds}s "
        f"merge_short_tail={cfg.segmentation.merge_short_tail} "
        f"(min_tail={cfg.segmentation.min_tail_seconds}s) "
        f"snap={cfg.segmentation.sentence_snap_tolerance_seconds}s "
        f"force={force}",
        f"loading whisper model ({ctx.whisper_model}, device={ctx.device})...",
    ]
    yield IngestProgress(0.0, "\n".join(log))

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
        yield IngestProgress(0.0, "\n".join(log))

        if _is_cancelled():
            cancelled = True
        else:
            for i, path in enumerate(paths):
                if _is_cancelled():
                    cancelled = True
                    break
                log.append(f"[{i + 1}/{len(paths)}] {path.name}")
                last_frac = i / len(paths)
                yield IngestProgress(last_frac, "\n".join(log))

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
                            yield IngestProgress(last_frac, "\n".join(log))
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
                yield IngestProgress(last_frac, "\n".join(log))

    if n_ok > 0:
        log.append("building/checking search indexes...")
        yield IngestProgress((last_frac if cancelled else 0.99), "\n".join(log))
        t_idx = time.perf_counter()
        idx_status = search_mod.ensure_indexes(ctx.tables, replace=False)
        log[-1] = (
            f"  indexes: fts_text={idx_status.fts_text} "
            f"vec_text={idx_status.vec_text} vec_visual={idx_status.vec_visual} "
            f"vec_frames={idx_status.vec_frames} "
            f"({time.perf_counter() - t_idx:.1f}s)"
        )

    status_label = "cancelled" if cancelled else "done"
    final_frac = last_frac if cancelled else 1.0
    log.append(
        f"{status_label} — succeeded={n_ok} skipped={n_skip} failed={n_fail} "
        f"segments_written={n_segments} ({time.perf_counter() - t_batch:.1f}s)"
    )
    yield IngestProgress(final_frac, "\n".join(log))


# -- scene cards --------------------------------------------------------------


def run_analyze_streaming(
    ctx: AppContext,
    video_id: str = "",
    *,
    rebuild: bool = False,
    vlm_url: str = DEFAULT_VLM_URL,
    vlm_model: str = DEFAULT_VLM_MODEL,
    cancel_event: threading.Event | None = None,
) -> Iterator[IngestProgress]:
    """Make scene cards for one video, or for every video without `video_id`.

    Yields after each card. Cancelling takes effect once the segment in progress is
    done; every finished card is kept, and the next run continues from there.
    """

    def _check_cancelled() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise IngestCancelled

    videos = [v for v in store.list_video_names(ctx.tables) if video_id in ("", v.video_id)]
    if not videos:
        yield IngestProgress(1.0, "no videos to analyze")
        return
    log: list[str] = []
    made = failed = 0
    fraction = 0.0
    ended = "done"
    ready = False
    try:
        vlm = LocalVLM(vlm_url, vlm_model)
        for i, video in enumerate(videos):
            fraction = i / len(videos)
            log.append(f"[{i + 1}/{len(videos)}] {video.name}")
            try:
                _check_cancelled()
                work = scene_cards.find_work(ctx.tables, video.video_id, rebuild=rebuild)
                if not work.segments:
                    log.append("  every segment already has a card")
                    yield IngestProgress(fraction, "\n".join(log))
                    continue
                if not ready:
                    log.append("  waiting for the local model...")
                    yield IngestProgress(fraction, "\n".join(log))
                    vlm.check(_check_cancelled)
                    ready = True
                    log.pop()
                total = len(work.segments)
                log.append(f"  {total} segments to describe")
                yield IngestProgress(fraction, "\n".join(log))
                results = scene_cards.make_cards(
                    ctx.tables, vlm, ctx.text_embedder, work, check_cancelled=_check_cancelled
                )
                for n, result in enumerate(results, start=1):
                    made += result.card is not None
                    failed += result.card is None
                    fraction = (i + n / total) / len(videos)
                    log.append(f"  [{n}/{total}] {result}")
                    yield IngestProgress(fraction, "\n".join(log))
            except ValueError as exc:  # this video was deleted or ingested again meanwhile
                log.append(f"  skipped: {exc}")
        fraction = 1.0
    except IngestCancelled:
        ended = "cancelled"
    except (VLMError, ValueError) as exc:
        ended = "stopped"
        log.append(f"  {exc}")
    finally:
        # Also when the browser goes away, which closes this generator.
        if made:
            scene_cards.index_cards(ctx.tables)
    log.append(f"{ended}: {made} card{'' if made == 1 else 's'} made, {failed} failed")
    if failed or ended == "cancelled":
        log.append("Analyze again to continue with the segments that have no card.")
    yield IngestProgress(fraction, "\n".join(log))


# -- Gradio app ---------------------------------------------------------------


class _CancellableRun:
    """Lets a Cancel button stop a run between steps, and tell if there is one."""

    def __init__(self) -> None:
        self.cancelled = threading.Event()
        self._lock = threading.Lock()
        self._running = False

    def __enter__(self) -> threading.Event:
        with self._lock:
            self._running = True
            self.cancelled.clear()
        return self.cancelled

    def __exit__(self, *_: object) -> None:
        with self._lock:
            self._running = False

    def cancel(self) -> bool:
        """Ask the run to stop; False if nothing is running."""
        with self._lock:
            if self._running:
                self.cancelled.set()
            return self._running


def _card_choice(label: str, choices: Any) -> gr.Dropdown:
    options = [("Any", ""), *((c.capitalize(), c) for c in get_args(choices))]
    return gr.Dropdown(options, value="", label=label, filterable=False)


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
        kind: str | None = None,
        mood: str | None = None,
        setting: str | None = None,
        time_of_day: str | None = None,
        place: str | None = None,
    ) -> tuple[list[list[Any]], list[search_mod.SearchHit]]:
        card_filter = store.card_filter_sql(
            kind=kind,
            mood=mood,
            setting=setting,
            time_of_day=time_of_day,
            place=(place or "").strip(),
        )
        try:
            rows, hits = run_search(
                ctx, query, mode, image, limit, sql_filter, visual_weight, card_filter
            )
        except (ValueError, RuntimeError) as exc:
            raise gr.Error(str(exc)) from exc
        if card_filter and ctx.tables.scene_cards.count_rows() == 0:
            gr.Warning("There are no scene cards to filter on. Make them in the Database tab.")
        return rows, hits

    def _on_select(
        raw_hits: list[search_mod.SearchHit] | None,
        evt: gr.SelectData,
    ) -> tuple[str | None, str]:
        idx: Any = evt.index if evt is not None else None
        if isinstance(idx, (list, tuple)) and idx:
            idx = idx[0]
        hits = raw_hits or []
        if not isinstance(idx, int) or not 0 <= idx < len(hits):
            return None, ""
        hit = hits[idx]
        details = segment_details(
            hit.title, hit.summary, f"{hit.time_range()} · {hit.relative_path}"
        )
        card = card_markdown(store.get_scene_card(ctx.tables, hit.segment_id))
        return play_clip(ctx, hits, idx), f"{details}\n\n{card}".strip()

    # -- Database tab callbacks --
    def _on_video_select(
        videos_data: Any,
        evt: gr.SelectData,
    ) -> tuple[Any, ...]:
        """Resolve a click on the videos dataframe to (selected video_id,
        segment rows, keyframe gallery, gallery frames, clip, keyframe, details).
        The players are cleared until a segment is picked."""
        idx: Any = evt.index if evt is not None else None
        if isinstance(idx, (list, tuple)) and idx:
            idx = idx[0]
        vid = selected_video_id_from_table(videos_data, idx) if isinstance(idx, int) else None
        if vid is None:
            return "", *_empty_drilldown()
        segs = list_segments_for_video(ctx.tables, vid)
        frames = keyframe_gallery(ctx.tables, vid)
        segment_rows = _table_rows(segs, SEGMENTS_COLUMNS)
        gallery = gr.update(value=[(f.path, f.caption) for f in frames], selected_index=None)
        return vid, segment_rows, gallery, frames, *_empty_drilldown()[3:]

    def _empty_drilldown() -> tuple[Any, ...]:
        """Cleared (segments, gallery, gallery frames, clip, keyframe, details)."""
        return (
            [],
            gr.update(value=[], selected_index=None),
            [],
            gr.update(value=None, label=CLIP_LABEL),
            gr.update(value=None, label=KEYFRAME_LABEL),
            "",
        )

    def _show_segment(
        segment_id: str, frame_path: str | None = None, *, with_card: bool = True
    ) -> tuple[Any, Any, Any]:
        media = segment_media(ctx.tables, segment_id)
        video_id, _, number = segment_id.rpartition(":")
        n = int(number)
        details = next(
            (
                segment_details(s.title, s.summary, s.time)
                for s in list_segments_for_video(ctx.tables, video_id)
                if s.idx == n
            ),
            "",
        )
        if with_card:
            card = card_markdown(store.get_scene_card(ctx.tables, segment_id))
            details = f"{details}\n\n{card}".strip()
        return (
            gr.update(value=media.clip_path, label=f"{CLIP_LABEL} · segment #{n}"),
            gr.update(
                value=frame_path or media.keyframe_path, label=f"{KEYFRAME_LABEL} · segment #{n}"
            ),
            details,
        )

    # -- Mind map tab callbacks --
    def _video_choices() -> list[tuple[str, str]]:
        return [(v.name, v.video_id) for v in store.list_video_names(ctx.tables)]

    def _show_map(video_id: str | None) -> tuple[Any, ...]:
        """(map, summary, clip, details) for a video, drawn if it has a map."""
        cleared = (gr.update(value=None, label=CLIP_LABEL), "")
        if not video_id:
            return "", "", *cleared
        mind_map = store.get_mind_map(ctx.tables, video_id)
        if mind_map is None:
            return "", NO_MIND_MAP, *cleared
        names = {i: name for name, i in _video_choices()}
        name = mindmap.display_name(names.get(video_id, video_id))
        branches = mindmap.video_branches(ctx.tables, video_id)
        return mindmap.render_mind_map(name, mind_map, branches), mind_map.summary, *cleared

    def _on_map_tab(video_id: str | None) -> tuple[Any, ...]:
        choices = _video_choices()
        ids = [i for _, i in choices]
        chosen = video_id if video_id in ids else (ids[0] if ids else None)
        return gr.update(choices=choices, value=chosen), *_show_map(chosen)

    def _on_build_map(video_id: str | None, url: str, model: str) -> tuple[Any, ...]:
        if not video_id:
            raise gr.Error("Choose a video first.")
        try:
            vlm = LocalVLM(
                (url or "").strip() or DEFAULT_VLM_URL, (model or "").strip() or DEFAULT_VLM_MODEL
            )
            mindmap.ensure_mind_map(ctx.tables, vlm, video_id, rebuild=True)
        except (VLMError, ValueError) as exc:
            raise gr.Error(str(exc)) from exc
        return _show_map(video_id)

    def _on_map_pick(video_id: str | None, evt: gr.EventData) -> tuple[Any, Any]:
        """Play the clicked part, or describe the clicked theme."""
        kind, number = getattr(evt, "kind", None), getattr(evt, "number", None)
        if not video_id or not isinstance(number, int) or number < 0:
            return gr.update(), gr.update()
        if kind == "part":
            # Without the card, which would push the map down.
            segment_id = store.segment_id_for(video_id, number)
            clip, _, details = _show_segment(segment_id, with_card=False)
            return clip, details
        mind_map = store.get_mind_map(ctx.tables, video_id)
        if kind != "theme" or mind_map is None or number >= len(mind_map.themes):
            return gr.update(), gr.update()
        theme = mind_map.themes[number]
        parts = "1 part" if len(theme.segments) == 1 else f"{len(theme.segments)} parts"
        return gr.update(), segment_details(theme.title, theme.summary, parts)

    def _on_frame_select(
        frames: list[GalleryFrame] | None, evt: gr.SelectData
    ) -> tuple[Any, Any, Any]:
        idx: Any = evt.index
        if not isinstance(idx, int) or not 0 <= idx < len(frames or []):
            return gr.update(), gr.update(), gr.update()
        frame = (frames or [])[idx]
        return _show_segment(frame.segment_id, frame.path)

    def _on_segment_select(video_id: str, evt: gr.SelectData) -> tuple[Any, Any, Any]:
        # Use the clicked row's own `idx` cell, not its position, so the right
        # segment plays even after the user re-sorts the table.
        row: Any = evt.row_value
        if not video_id or not row or row[0] in (None, ""):
            return gr.update(), gr.update(), gr.update()
        return _show_segment(store.segment_id_for(video_id, int(row[0])))

    def _on_refresh_db() -> tuple[Any, ...]:
        rows = list_videos(ctx.tables)
        videos_df = _table_rows(rows, VIDEOS_COLUMNS)
        return db_stats_markdown(ctx.tables, ctx.db_path), videos_df, "", *_empty_drilldown()

    def _on_delete_video(video_id: str, confirm: bool) -> tuple[Any, ...]:
        status = delete_video_action(ctx.tables, video_id, confirm=confirm)
        rows = list_videos(ctx.tables)
        stats = db_stats_markdown(ctx.tables, ctx.db_path)
        videos_df = _table_rows(rows, VIDEOS_COLUMNS)
        if status.startswith("deleted "):
            return status, False, stats, videos_df, "", *_empty_drilldown()
        return status, confirm, stats, videos_df, *(gr.update() for _ in range(7))

    def _on_rebuild_indexes() -> tuple[str, str]:
        return (
            rebuild_indexes_action(ctx.tables),
            db_stats_markdown(ctx.tables, ctx.db_path),
        )

    # -- Scene card callbacks (Database tab) --
    analyze_run = _CancellableRun()

    def _on_analyze(
        video_id: str, rebuild: bool, vlm_url: str, vlm_model: str
    ) -> Iterator[tuple[int, str]]:
        with analyze_run as cancel_event:
            for update in run_analyze_streaming(
                ctx,
                video_id,
                rebuild=rebuild,
                vlm_url=(vlm_url or "").strip() or DEFAULT_VLM_URL,
                vlm_model=(vlm_model or "").strip() or DEFAULT_VLM_MODEL,
                cancel_event=cancel_event,
            ):
                yield round(update.fraction * 100), update.log

    def _on_analyze_selected(
        video_id: str, rebuild: bool, vlm_url: str, vlm_model: str
    ) -> Iterator[tuple[int, str]]:
        if not video_id:
            raise gr.Error("Click a video in the table first.")
        yield from _on_analyze(video_id, rebuild, vlm_url, vlm_model)

    def _on_analyze_all(rebuild: bool, vlm_url: str, vlm_model: str) -> Iterator[tuple[int, str]]:
        yield from _on_analyze("", rebuild, vlm_url, vlm_model)

    def _on_cancel_analyze() -> None:
        if analyze_run.cancel():
            gr.Info("Stopping after the current segment…")
        else:
            gr.Info("No analysis is currently running.")

    def _refresh_counts() -> tuple[str, list[list[Any]]]:
        videos_df = _table_rows(list_videos(ctx.tables), VIDEOS_COLUMNS)
        return db_stats_markdown(ctx.tables, ctx.db_path), videos_df

    # -- Ingest tab callbacks --
    ingest_run = _CancellableRun()

    def _on_discover(root: str, include: str, exclude: str) -> list[list[Any]]:
        root_str = (root or "").strip()
        inc = tuple(p.strip() for p in (include or "").split(",") if p.strip()) or DEFAULT_INCLUDE
        exc = tuple(p.strip() for p in (exclude or "").split(",") if p.strip())
        if not root_str:
            return []
        rows = discover_for_table(Path(root_str), include=inc, exclude=exc)
        return _table_rows(rows, DISCOVER_COLUMNS)

    def _on_segment_by(segment_by: SegmentStrategy) -> tuple[Any, Any]:
        """Show only the options that the chosen way of segmenting uses."""
        return gr.update(visible=segment_by == "semantic"), gr.update(visible=segment_by == "fixed")

    def _on_ingest(
        root: str,
        include: str,
        exclude: str,
        segment_by: SegmentStrategy,
        describe_pictures: bool,
        vlm_url: str,
        vlm_model: str,
        segment_seconds: float,
        overlap_seconds: float,
        merge_short_tail: bool,
        min_tail_seconds: float,
        sentence_snap_tolerance: float,
        frame_position: float,
        frames_per_segment: int,
        frame_jpeg_quality: int,
        frame_max_long_edge: int,
        force: bool,
    ) -> Iterator[tuple[int, str]]:
        with ingest_run as ingest_cancel:
            root_str = (root or "").strip()
            if not root_str:
                yield 100, "no path provided"
                return
            inc = (
                tuple(p.strip() for p in (include or "").split(",") if p.strip()) or DEFAULT_INCLUDE
            )
            exc = tuple(p.strip() for p in (exclude or "").split(",") if p.strip())
            for update in run_ingest_streaming(
                ctx,
                Path(root_str),
                segment_by=segment_by,
                describe_pictures=describe_pictures,
                vlm_url=(vlm_url or "").strip() or DEFAULT_VLM_URL,
                vlm_model=(vlm_model or "").strip() or DEFAULT_VLM_MODEL,
                segment_seconds=segment_seconds,
                overlap_seconds=overlap_seconds,
                merge_short_tail=merge_short_tail,
                min_tail_seconds=min_tail_seconds,
                sentence_snap_tolerance=sentence_snap_tolerance,
                frame_position=frame_position,
                frames_per_segment=int(frames_per_segment),
                frame_jpeg_quality=frame_jpeg_quality,
                frame_max_long_edge=frame_max_long_edge,
                include=inc,
                exclude=exc,
                force=force,
                cancel_event=ingest_cancel,
            ):
                yield round(update.fraction * 100), update.log

    def _on_cancel() -> None:
        if ingest_run.cancel():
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
                    segment_by_in = gr.Radio(
                        ["semantic", "fixed"],
                        value="semantic",
                        label="segment_by",
                        info="semantic = a local model cuts where the subject or scene changes · "
                        "fixed = equal lengths",
                    )
                    with gr.Column(visible=True) as semantic_options, gr.Row():
                        describe_pictures_in = gr.Checkbox(value=True, label="describe_pictures")
                        vlm_url_in = gr.Textbox(value=DEFAULT_VLM_URL, label="vlm_url")
                        vlm_model_in = gr.Textbox(
                            value=DEFAULT_VLM_MODEL, label="vlm_model (mlx-vlm only)"
                        )
                    with gr.Column(visible=False) as fixed_options:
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
                    segment_by_in.change(
                        fn=_on_segment_by,
                        inputs=[segment_by_in],
                        outputs=[semantic_options, fixed_options],
                        show_progress="hidden",
                    )

                with gr.Accordion("Frame sampling", open=False), gr.Row():
                    frame_position_in = gr.Slider(0.0, 1.0, value=0.5, step=0.05, label="position")
                    frames_per_segment_in = gr.Slider(
                        1, MAX_FRAMES_PER_SEGMENT, value=1, step=1, label="frames_per_segment"
                    )
                    jpeg_quality_in = gr.Slider(1, 100, value=85, step=1, label="jpeg_quality")
                    max_edge_in = gr.Slider(64, 1024, value=512, step=32, label="max_long_edge")

                force_in = gr.Checkbox(value=False, label="--force (re-ingest if already indexed)")

                with gr.Row():
                    run_btn = gr.Button("Run ingest", variant="primary")
                    cancel_btn = gr.Button("Cancel", variant="stop")

                progress_out = gr.Slider(
                    0,
                    100,
                    value=0,
                    step=1,
                    label="Progress (%)",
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
                        segment_by_in,
                        describe_pictures_in,
                        vlm_url_in,
                        vlm_model_in,
                        segment_seconds_in,
                        overlap_seconds_in,
                        merge_short_tail_in,
                        min_tail_seconds_in,
                        sentence_snap_in,
                        frame_position_in,
                        frames_per_segment_in,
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
                        with gr.Accordion("Scene card filters", open=False):
                            with gr.Row():
                                kind_in = _card_choice("Kind", scene_cards.Kind)
                                mood_in = _card_choice("Mood", scene_cards.Mood)
                            with gr.Row():
                                setting_in = _card_choice("Setting", scene_cards.Setting)
                                time_of_day_in = _card_choice("Time of day", scene_cards.TimeOfDay)
                            place_in = gr.Textbox(
                                label="Place contains",
                                placeholder="cellar",
                                info="These leave out segments without a scene card.",
                            )
                        search_btn = gr.Button("Search", variant="primary")
                    with gr.Column(scale=3):
                        video = gr.Video(
                            label="Selected clip",
                            height=320,
                            autoplay=True,
                        )
                        clip_details = gr.Markdown()
                        results_table = gr.Dataframe(
                            headers=SEARCH_RESULT_COLUMNS,
                            column_widths=["6%", "11%", "26%", "16%", "21%", "20%"],
                            label="Results · click a row to play the clip",
                            interactive=False,
                            wrap=True,
                        )

                raw_hits_state = gr.State([])
                card_filters = [kind_in, mood_in, setting_in, time_of_day_in, place_in]

                search_btn.click(
                    fn=_on_search,
                    inputs=[
                        query_in,
                        mode_in,
                        image_in,
                        limit_in,
                        filter_in,
                        visual_weight_in,
                        *card_filters,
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
                        *card_filters,
                    ],
                    outputs=[results_table, raw_hits_state],
                )
                results_table.select(
                    fn=_on_select,
                    inputs=[raw_hits_state],
                    outputs=[video, clip_details],
                )

            # ========================== MIND MAP ==========================
            with gr.Tab("Mind map") as map_tab:
                with gr.Row(equal_height=False):
                    with gr.Column(scale=3):
                        map_video = gr.Dropdown(
                            choices=_video_choices(), value=None, label="Video", interactive=True
                        )
                        map_summary = gr.Markdown()
                        map_build_btn = gr.Button("Build mind map", size="sm")
                    with gr.Column(scale=2):
                        map_clip = gr.Video(
                            label=CLIP_LABEL, height=260, autoplay=True, interactive=False
                        )
                        # Room for the text, so the map below stays put when it appears.
                        map_details = gr.Markdown(min_height=110)
                map_html = gr.HTML(
                    css_template=mindmap.MIND_MAP_CSS,
                    js_on_load=mindmap.MIND_MAP_JS,
                )
                map_outputs = [map_html, map_summary, map_clip, map_details]
                map_tab.select(
                    fn=_on_map_tab, inputs=[map_video], outputs=[map_video, *map_outputs]
                )
                map_video.input(fn=_show_map, inputs=[map_video], outputs=map_outputs)
                map_html.click(fn=_on_map_pick, inputs=[map_video], outputs=[map_clip, map_details])

            # ========================== DATABASE ==========================
            with gr.Tab("Database") as database_tab:
                with gr.Row():
                    refresh_btn = gr.Button("Refresh")
                    reindex_btn = gr.Button("Rebuild indexes")
                stats_md = gr.Markdown(db_stats_markdown(ctx.tables, ctx.db_path))
                with gr.Accordion("Schema", open=False):
                    gr.Markdown(schema_markdown(ctx.tables))
                reindex_status = gr.Textbox(label="Reindex status", lines=4, interactive=False)

                initial_videos_rows = list_videos(ctx.tables)
                videos_table = gr.Dataframe(
                    value=_table_rows(initial_videos_rows, VIDEOS_COLUMNS),
                    headers=VIDEOS_COLUMNS,
                    label="Videos · click a row to drill in",
                    interactive=False,
                    wrap=True,
                    column_widths=["15%", "22%", "9%", "6%", "12%", "10%", "6%", "6%", "7%", "7%"],
                )
                selected_vid = gr.Textbox(label="Selected video_id", interactive=False)
                with gr.Accordion("Scene cards", open=False):
                    gr.Markdown(
                        "Have the local model describe what each segment shows, so search can "
                        "find it. Allow 10 to 15 seconds per segment. You can cancel and "
                        "continue later."
                    )
                    with gr.Row():
                        analyze_btn = gr.Button("Analyze selected video", variant="primary")
                        analyze_all_btn = gr.Button("Analyze every video")
                        analyze_cancel_btn = gr.Button("Cancel", variant="stop")
                    analyze_rebuild = gr.Checkbox(
                        value=False, label="Replace the cards already made"
                    )
                    analyze_progress = gr.Slider(
                        0, 100, value=0, step=1, label="Progress (%)", interactive=False
                    )
                    analyze_log = gr.Textbox(
                        label="Log", lines=8, max_lines=16, interactive=False, autoscroll=True
                    )
                with gr.Row():
                    db_clip = gr.Video(
                        label=CLIP_LABEL, height=320, autoplay=True, interactive=False
                    )
                    db_keyframe = gr.Image(label=KEYFRAME_LABEL, height=320, interactive=False)
                db_details = gr.Markdown()
                segments_table = gr.Dataframe(
                    headers=SEGMENTS_COLUMNS,
                    column_widths=["5%", "14%", "8%", "22%", "31%", "20%"],
                    label="Segments in order · click a row to play its clip",
                    interactive=False,
                    wrap=True,
                )
                keyframes_gallery = gr.Gallery(
                    label="Keyframes · click a frame to play its clip",
                    columns=6,
                    height=360,
                    object_fit="contain",
                    allow_preview=False,
                    interactive=False,
                )
                gallery_frames = gr.State([])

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

                drilldown = [
                    selected_vid,
                    segments_table,
                    keyframes_gallery,
                    gallery_frames,
                    db_clip,
                    db_keyframe,
                    db_details,
                ]
                database_tab.select(
                    fn=_on_refresh_db,
                    outputs=[stats_md, videos_table, *drilldown],
                )
                refresh_btn.click(
                    fn=_on_refresh_db,
                    outputs=[stats_md, videos_table, *drilldown],
                )
                videos_table.select(
                    fn=_on_video_select,
                    inputs=[videos_table],
                    outputs=drilldown,
                )
                keyframes_gallery.select(
                    fn=_on_frame_select,
                    inputs=[gallery_frames],
                    outputs=[db_clip, db_keyframe, db_details],
                )
                segments_table.select(
                    fn=_on_segment_select,
                    inputs=[selected_vid],
                    outputs=[db_clip, db_keyframe, db_details],
                )
                delete_btn.click(
                    fn=_on_delete_video,
                    inputs=[selected_vid, confirm_delete],
                    outputs=[
                        delete_status,
                        confirm_delete,
                        stats_md,
                        videos_table,
                        *drilldown,
                    ],
                )
                reindex_btn.click(
                    fn=_on_rebuild_indexes,
                    outputs=[reindex_status, stats_md],
                )

            # Defined after the Ingest tab, whose model server settings they use.
            for button, handler, chosen in (
                (analyze_btn, _on_analyze_selected, [selected_vid]),
                (analyze_all_btn, _on_analyze_all, []),
            ):
                button.click(
                    fn=handler,
                    inputs=[*chosen, analyze_rebuild, vlm_url_in, vlm_model_in],
                    outputs=[analyze_progress, analyze_log],
                    concurrency_id="analyze",
                    concurrency_limit=1,
                ).then(fn=_refresh_counts, outputs=[stats_md, videos_table])
            analyze_cancel_btn.click(
                fn=_on_cancel_analyze, concurrency_limit=None, show_progress="hidden"
            )
            map_build_btn.click(
                fn=_on_build_map,
                inputs=[map_video, vlm_url_in, vlm_model_in],
                outputs=map_outputs,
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
