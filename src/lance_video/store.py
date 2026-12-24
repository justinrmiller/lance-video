from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import lancedb
import pyarrow as pa

from lance_video.models import TranscriptWord
from lance_video.schema import (
    FRAMES_TABLE,
    METADATA_TABLE,
    MIND_MAPS_TABLE,
    SCENE_CARDS_TABLE,
    SEGMENTS_TABLE,
    TEXT_EMBED_DIM,
    TIMELINES_TABLE,
    VIDEOS_TABLE,
    VISION_EMBED_DIM,
    frames_schema,
    metadata_schema,
    mind_maps_schema,
    scene_cards_schema,
    segments_schema,
    timelines_schema,
    videos_schema,
)
from lance_video.shots import ShotChange

# -- ids ----------------------------------------------------------------------


def video_id_for_path(path: Path) -> str:
    """Stable identifier for a video file: sha256 of the absolute path, first
    16 hex chars.

    Note: moving the source file invalidates this ID. Acceptable for v1;
    content-hash v2 is a known follow-up.
    """
    absolute = str(Path(path).resolve())
    return hashlib.sha256(absolute.encode("utf-8")).hexdigest()[:16]


def segment_id_for(video_id: str, idx: int) -> str:
    return f"{video_id}:{idx:06d}"


# -- records ------------------------------------------------------------------


@dataclass
class VideoRow:
    """Wire-level row for the `videos` table."""

    video_id: str
    source_path: str
    relative_path: str
    duration_s: float
    fps: float
    width: int
    height: int
    codec: str
    size_bytes: int
    ingested_at: datetime
    segment_seconds: float
    overlap_seconds: float
    transcript_full: str

    def to_pyarrow_dict(self) -> dict[str, Any]:
        return {
            "video_id": self.video_id,
            "source_path": self.source_path,
            "relative_path": self.relative_path,
            "duration_s": float(self.duration_s),
            "fps": float(self.fps),
            "width": int(self.width),
            "height": int(self.height),
            "codec": self.codec,
            "size_bytes": int(self.size_bytes),
            "ingested_at": self.ingested_at,
            "segment_seconds": float(self.segment_seconds),
            "overlap_seconds": float(self.overlap_seconds),
            "transcript_full": self.transcript_full,
        }


@dataclass
class SegmentRow:
    """Wire-level row for the `segments` table."""

    segment_id: str
    video_id: str
    idx: int
    start_s: float
    end_s: float
    keyframe_t_s: float
    text: str
    text_embedding: Sequence[float]
    visual_embedding: Sequence[float]
    clip_bytes: bytes
    keyframe_jpeg: bytes

    def __post_init__(self) -> None:
        if len(self.text_embedding) != TEXT_EMBED_DIM:
            raise ValueError(
                f"text_embedding has dim {len(self.text_embedding)}, expected {TEXT_EMBED_DIM}"
            )
        if len(self.visual_embedding) != VISION_EMBED_DIM:
            raise ValueError(
                f"visual_embedding has dim {len(self.visual_embedding)}, "
                f"expected {VISION_EMBED_DIM}"
            )

    def to_pyarrow_dict(self) -> dict[str, Any]:
        return {
            "segment_id": self.segment_id,
            "video_id": self.video_id,
            "idx": int(self.idx),
            "start_s": float(self.start_s),
            "end_s": float(self.end_s),
            "keyframe_t_s": float(self.keyframe_t_s),
            "text": self.text,
            "text_embedding": [float(x) for x in self.text_embedding],
            "visual_embedding": [float(x) for x in self.visual_embedding],
            "clip_bytes": bytes(self.clip_bytes),
            "keyframe_jpeg": bytes(self.keyframe_jpeg),
        }


@dataclass
class FrameRow:
    """Wire-level row for the `frames` table: one extra frame of a segment."""

    segment_id: str
    video_id: str
    idx: int
    start_s: float
    end_s: float
    keyframe_t_s: float
    text: str
    frames_per_segment: int
    visual_embedding: Sequence[float]
    keyframe_jpeg: bytes

    def __post_init__(self) -> None:
        if len(self.visual_embedding) != VISION_EMBED_DIM:
            raise ValueError(
                f"visual_embedding has dim {len(self.visual_embedding)}, "
                f"expected {VISION_EMBED_DIM}"
            )

    def to_pyarrow_dict(self) -> dict[str, Any]:
        return {
            "segment_id": self.segment_id,
            "video_id": self.video_id,
            "idx": int(self.idx),
            "start_s": float(self.start_s),
            "end_s": float(self.end_s),
            "keyframe_t_s": float(self.keyframe_t_s),
            "text": self.text,
            "frames_per_segment": int(self.frames_per_segment),
            "visual_embedding": [float(x) for x in self.visual_embedding],
            "keyframe_jpeg": bytes(self.keyframe_jpeg),
        }


@dataclass(frozen=True)
class Topic:
    """What a segment is about."""

    title: str
    summary: str


@dataclass(frozen=True)
class Timeline:
    """A video's word timings and shot changes, and how it was segmented.

    `topics` has one entry per segment in `idx` order, or none for fixed segments.
    """

    video_id: str
    segment_strategy: str
    words: list[TranscriptWord]
    shots: list[ShotChange]
    topics: list[Topic]


@dataclass(frozen=True)
class VideoName:
    video_id: str
    name: str


@dataclass(frozen=True)
class Theme:
    """A main subject of a video and the `idx` of each segment about it."""

    title: str
    summary: str
    segments: list[int]


@dataclass(frozen=True)
class MindMap:
    """What a whole video is about. Every segment belongs to exactly one theme."""

    video_id: str
    summary: str
    themes: list[Theme]


@dataclass(frozen=True)
class SceneCard:
    """What one segment shows. `text` is all of it as one searchable text."""

    segment_id: str
    video_id: str
    idx: int
    description: str
    kind: str
    place: str
    setting: str
    time_of_day: str
    mood: str
    people: list[str]
    actions: list[str]
    objects: list[str]
    topics: list[str]
    screen_text: list[str]
    text: str
    text_embedding: list[float]
    model: str
    prompt_version: int


@dataclass(frozen=True)
class VideoKeyframe:
    """One stored frame's JPEG plus the timing needed to label it."""

    segment_id: str
    idx: int
    start_s: float
    end_s: float
    t_s: float
    jpeg: bytes


# -- tables -------------------------------------------------------------------


@dataclass
class StoreTables:
    db: lancedb.DBConnection
    videos: lancedb.table.Table
    segments: lancedb.table.Table
    frames: lancedb.table.Table
    timelines: lancedb.table.Table
    mind_maps: lancedb.table.Table
    scene_cards: lancedb.table.Table
    metadata: lancedb.table.Table


def is_remote_uri(db_path: Path | str) -> bool:
    """Return True when `db_path` has a URI scheme such as `s3://`."""
    return "://" in str(db_path)


def normalize_db_path(db_path: Path | str) -> Path | str:
    """Keep remote URIs as unmodified strings; normalize local paths to `Path`."""
    if isinstance(db_path, str) and is_remote_uri(db_path):
        return db_path
    return Path(db_path)


def connect(db_path: Path | str) -> lancedb.DBConnection:
    # Without an interval, open tables stay pinned to the version they last saw,
    # so a running UI would never show videos ingested by a separate CLI process.
    return lancedb.connect(str(db_path), read_consistency_interval=timedelta(0))


def _list_table_names(db: lancedb.DBConnection) -> list[str]:
    """Return the names of tables in `db`.

    `DBConnection.list_tables()` returns a paginated response object in newer
    lancedb versions; older versions returned a plain list. This helper papers
    over the difference. The `str(...)` coercion both flattens that union for
    the type checkers and guards against unexpected shapes.
    """
    result = db.list_tables()
    tables = getattr(result, "tables", result)
    return [str(name) for name in tables]


def _open_or_create(db: lancedb.DBConnection, name: str, schema: pa.Schema) -> lancedb.table.Table:
    if name in _list_table_names(db):
        return db.open_table(name)
    return db.create_table(name, schema=schema)


def ensure_tables(db: lancedb.DBConnection) -> StoreTables:
    """Open or create every table. Idempotent: existing data is preserved.

    Re-running this on an existing DB just opens the tables in place — it never
    rewrites or migrates schemas.
    """
    videos = _open_or_create(db, VIDEOS_TABLE, videos_schema)
    segments = _open_or_create(db, SEGMENTS_TABLE, segments_schema)
    frames = _open_or_create(db, FRAMES_TABLE, frames_schema)
    timelines = _open_or_create(db, TIMELINES_TABLE, timelines_schema)
    mind_maps = _open_or_create(db, MIND_MAPS_TABLE, mind_maps_schema)
    scene_cards = _open_or_create(db, SCENE_CARDS_TABLE, scene_cards_schema)
    metadata = _open_or_create(db, METADATA_TABLE, metadata_schema)
    return StoreTables(
        db=db,
        videos=videos,
        segments=segments,
        frames=frames,
        timelines=timelines,
        mind_maps=mind_maps,
        scene_cards=scene_cards,
        metadata=metadata,
    )


# -- video upsert -------------------------------------------------------------


def _escape_sql_str(value: str) -> str:
    return value.replace("'", "''")


def get_video(tables: StoreTables, video_id: str) -> dict[str, Any] | None:
    rows = (
        tables.videos.search()
        .where(f"video_id = '{_escape_sql_str(video_id)}'")
        .limit(1)
        .to_arrow()
        .to_pylist()
    )
    return rows[0] if rows else None


def upsert_video(tables: StoreTables, row: VideoRow) -> None:
    """Replace any existing `videos` row with the same video_id and add `row`."""
    tables.videos.delete(f"video_id = '{_escape_sql_str(row.video_id)}'")
    tables.videos.add([row.to_pyarrow_dict()])


def delete_video(tables: StoreTables, video_id: str) -> None:
    """Remove the video row and everything stored about that video."""
    escaped = _escape_sql_str(video_id)
    tables.videos.delete(f"video_id = '{escaped}'")
    tables.segments.delete(f"video_id = '{escaped}'")
    tables.frames.delete(f"video_id = '{escaped}'")
    tables.timelines.delete(f"video_id = '{escaped}'")
    tables.mind_maps.delete(f"video_id = '{escaped}'")
    tables.scene_cards.delete(f"video_id = '{escaped}'")


# -- segment upsert -----------------------------------------------------------


def upsert_segments(tables: StoreTables, rows: Iterable[SegmentRow]) -> int:
    """Replace all existing segments for the video_ids appearing in `rows`
    with the given rows. Returns the number of rows written.

    The delete-then-add is scoped per-video-id rather than per-segment-id so
    that re-segmenting a video with a different segment length cleans up the
    stale rows in one shot.
    """
    rows = list(rows)
    if not rows:
        return 0

    video_ids = sorted({r.video_id for r in rows})
    quoted = ", ".join(f"'{_escape_sql_str(vid)}'" for vid in video_ids)
    tables.segments.delete(f"video_id IN ({quoted})")

    payload = [r.to_pyarrow_dict() for r in rows]
    tables.segments.add(payload)
    return len(payload)


def upsert_frames(tables: StoreTables, rows: Iterable[FrameRow]) -> int:
    """Replace the extra frames of every video appearing in `rows`."""
    rows = list(rows)
    if not rows:
        return 0
    quoted = ", ".join(f"'{_escape_sql_str(v)}'" for v in sorted({r.video_id for r in rows}))
    tables.frames.delete(f"video_id IN ({quoted})")
    tables.frames.add([r.to_pyarrow_dict() for r in rows])
    return len(rows)


def upsert_timeline(tables: StoreTables, timeline: Timeline) -> None:
    tables.timelines.delete(f"video_id = '{_escape_sql_str(timeline.video_id)}'")
    row = {
        "video_id": timeline.video_id,
        "segment_strategy": timeline.segment_strategy,
        "words": [w.model_dump() for w in timeline.words],
        "shots": [asdict(s) for s in timeline.shots],
        "topics": [asdict(t) for t in timeline.topics],
    }
    tables.timelines.add(pa.Table.from_pylist([row], schema=timelines_schema))


def get_timeline(tables: StoreTables, video_id: str) -> Timeline | None:
    """Return `video_id`'s timeline, or None if it was ingested before they existed."""
    rows = (
        tables.timelines.search()
        .where(f"video_id = '{_escape_sql_str(video_id)}'")
        .limit(1)
        .to_arrow()
        .to_pylist()
    )
    if not rows:
        return None
    return Timeline(
        video_id=video_id,
        segment_strategy=rows[0]["segment_strategy"],
        words=[TranscriptWord(**w) for w in rows[0]["words"]],
        shots=[ShotChange(**s) for s in rows[0]["shots"]],
        topics=[Topic(**t) for t in rows[0]["topics"]],
    )


def upsert_mind_map(tables: StoreTables, mind_map: MindMap) -> None:
    tables.mind_maps.delete(f"video_id = '{_escape_sql_str(mind_map.video_id)}'")
    tables.mind_maps.add(pa.Table.from_pylist([asdict(mind_map)], schema=mind_maps_schema))


def get_mind_map(tables: StoreTables, video_id: str) -> MindMap | None:
    rows = (
        tables.mind_maps.search()
        .where(f"video_id = '{_escape_sql_str(video_id)}'")
        .limit(1)
        .to_arrow()
        .to_pylist()
    )
    if not rows:
        return None
    return MindMap(video_id, rows[0]["summary"], [Theme(**t) for t in rows[0]["themes"]])


def upsert_scene_card(tables: StoreTables, card: SceneCard) -> None:
    tables.scene_cards.delete(f"segment_id = '{_escape_sql_str(card.segment_id)}'")
    tables.scene_cards.add(pa.Table.from_pylist([asdict(card)], schema=scene_cards_schema))


def get_scene_cards(tables: StoreTables, video_id: str) -> list[SceneCard]:
    """Return the cards of `video_id` in segment order; segments not analyzed have none."""
    rows = (
        tables.scene_cards.search()
        .where(f"video_id = '{_escape_sql_str(video_id)}'")
        .limit(None)
        .to_arrow()
        .to_pylist()
    )
    return sorted((SceneCard(**r) for r in rows), key=lambda c: c.idx)


def get_scene_card(tables: StoreTables, segment_id: str) -> SceneCard | None:
    rows = (
        tables.scene_cards.search()
        .where(f"segment_id = '{_escape_sql_str(segment_id)}'")
        .limit(1)
        .to_arrow()
        .to_pylist()
    )
    return SceneCard(**rows[0]) if rows else None


def count_cards_for_video(tables: StoreTables, video_id: str) -> int:
    return int(tables.scene_cards.count_rows(f"video_id = '{_escape_sql_str(video_id)}'"))


def get_card_descriptions(tables: StoreTables, segment_ids: Iterable[str]) -> dict[str, str]:
    """What is seen in each of these segments, for those with a scene card."""
    ids = set(segment_ids)
    if not ids or tables.scene_cards.count_rows() == 0:
        return {}
    rows = (
        tables.scene_cards.search()
        .where(in_filter("segment_id", ids))
        .select(["segment_id", "description"])
        .limit(len(ids))
        .to_arrow()
        .to_pylist()
    )
    return {r["segment_id"]: r["description"] for r in rows}


def get_topics(tables: StoreTables, video_ids: Iterable[str]) -> dict[str, list[Topic]]:
    """Map each video that has topics to them, without reading its word timings."""
    ids = ", ".join(f"'{_escape_sql_str(v)}'" for v in sorted(set(video_ids)))
    if not ids:
        return {}
    rows = (
        tables.timelines.search()
        .where(f"video_id IN ({ids})")
        .select(["video_id", "topics"])
        .limit(None)
        .to_arrow()
        .to_pylist()
    )
    return {r["video_id"]: [Topic(**t) for t in r["topics"]] for r in rows if r["topics"]}


def stored_frames_per_segment(tables: StoreTables, video_id: str) -> int:
    """The `frames_per_segment` setting `video_id` was ingested with."""
    rows = (
        tables.frames.search()
        .where(f"video_id = '{_escape_sql_str(video_id)}'")
        .select(["frames_per_segment"])
        .limit(1)
        .to_arrow()
        .to_pylist()
    )
    return int(rows[0]["frames_per_segment"]) if rows else 1


def count_segments_for_video(tables: StoreTables, video_id: str) -> int:
    """Number of segments stored for `video_id` (no row payload transferred)."""
    return int(tables.segments.count_rows(f"video_id = '{_escape_sql_str(video_id)}'"))


def list_video_names(tables: StoreTables) -> list[VideoName]:
    rows = (
        tables.videos.search().select(["video_id", "relative_path"]).limit(None).to_arrow()
    ).to_pylist()
    names = [VideoName(str(r["video_id"]), str(r["relative_path"])) for r in rows]
    return sorted(names, key=lambda v: (v.name, v.video_id))


def get_segments_for_video(tables: StoreTables, video_id: str) -> list[dict[str, Any]]:
    where = f"video_id = '{_escape_sql_str(video_id)}'"
    n = int(tables.segments.count_rows(where))
    if n == 0:
        return []
    rows: list[dict[str, Any]] = (
        tables.segments.search().where(where).limit(n).to_arrow().to_pylist()
    )
    return rows


def in_filter(column: str, values: Iterable[str]) -> str:
    """A SQL filter matching any of `values`, and nothing at all if there are none."""
    quoted = ", ".join(f"'{_escape_sql_str(v)}'" for v in sorted(set(values)))
    return f"{column} IN ({quoted or 'NULL'})"


def find_segment_ids(table: lancedb.table.Table, where: str) -> set[str]:
    """The IDs of the segments that `where` matches in `table`."""
    rows = table.search().where(where).select(["segment_id"]).limit(None).to_arrow()
    return set(rows["segment_id"].to_pylist())


def card_filter_sql(
    *,
    kind: str | None = None,
    setting: str | None = None,
    time_of_day: str | None = None,
    mood: str | None = None,
    place: str | None = None,
) -> str | None:
    """A SQL filter on `scene_cards`, or None if nothing is asked for.

    `place` matches any part of the card's place, since that is free text.
    """
    exact = {"kind": kind, "setting": setting, "time_of_day": time_of_day, "mood": mood}
    parts = [f"{name} = '{_escape_sql_str(v)}'" for name, v in exact.items() if v]
    if place:
        parts.append(f"contains(lower(place), '{_escape_sql_str(place.lower())}')")
    return " AND ".join(parts) or None


def get_videos_by_ids(tables: StoreTables, video_ids: Iterable[str]) -> dict[str, dict[str, Any]]:
    """Fetch just the `videos` rows for `video_ids`, keyed by video_id.

    Used to resolve search hits back to their source video without loading the
    whole `videos` table on every query.
    """
    ids = sorted({vid for vid in video_ids})
    if not ids:
        return {}
    quoted = ", ".join(f"'{_escape_sql_str(vid)}'" for vid in ids)
    rows: list[dict[str, Any]] = (
        tables.videos.search()
        .where(f"video_id IN ({quoted})")
        .limit(len(ids))
        .to_arrow()
        .to_pylist()
    )
    return {str(r["video_id"]): r for r in rows}


# -- blob reads ---------------------------------------------------------------

# Blob V2/V1 columns (`clip_bytes`, `keyframe_jpeg`) round-trip through standard
# reads as descriptors, not raw bytes. To get bytes back we resolve the
# segment to its row id, then ask the underlying lance dataset for the blob.
# Both steps use one `to_lance()` snapshot: a re-ingest replaces rows, so ids
# looked up separately could be gone by the time the blob is read.

BLOB_COLUMNS = frozenset({"clip_bytes", "keyframe_jpeg"})


def read_segment_blob(tables: StoreTables, segment_id: str, column: str) -> bytes:
    """Fetch the raw bytes from a blob column for a single segment."""
    if column not in BLOB_COLUMNS:
        raise ValueError(f"{column!r} is not a blob column; expected one of {sorted(BLOB_COLUMNS)}")

    ds = tables.segments.to_lance()
    arrow = ds.scanner(
        columns=["segment_id"],
        filter=f"segment_id = '{_escape_sql_str(segment_id)}'",
        limit=1,
        with_row_id=True,
    ).to_table()
    row_ids = arrow.column("_rowid").to_pylist()
    if not row_ids:
        raise KeyError(f"segment {segment_id!r} not found")

    blob_files = ds.take_blobs(column, ids=[row_ids[0]])
    blob = blob_files[0] if blob_files else None
    if blob is None:
        raise KeyError(f"segment {segment_id!r} has no {column!r} blob")
    return bytes(blob.read())


def read_video_keyframes(tables: StoreTables, video_id: str) -> list[VideoKeyframe]:
    """Fetch every frame JPEG for `video_id`, using one batched read per table.

    Ordered by segment, then time; frames with a null or empty JPEG are omitted.
    """
    found = _read_keyframes(tables.segments, video_id) + _read_keyframes(tables.frames, video_id)
    return sorted(found, key=lambda f: (f.idx, f.t_s))


def _read_keyframes(table: lancedb.table.Table, video_id: str) -> list[VideoKeyframe]:
    ds = table.to_lance()
    rows: list[dict[str, Any]] = (
        ds.scanner(
            columns=["segment_id", "idx", "start_s", "end_s", "keyframe_t_s"],
            filter=f"video_id = '{_escape_sql_str(video_id)}'",
            with_row_id=True,
        )
        .to_table()
        .to_pylist()
    )
    if not rows:
        return []
    row_ids = [r["_rowid"] for r in rows]
    # `take_blobs` returns one entry per requested id, in order (None for null).
    blobs = ds.take_blobs("keyframe_jpeg", ids=row_ids)
    out: list[VideoKeyframe] = []
    for row, blob in zip(rows, blobs, strict=True):
        data = bytes(blob.read()) if blob is not None else b""
        if data:
            out.append(
                VideoKeyframe(
                    segment_id=str(row["segment_id"]),
                    idx=int(row["idx"]),
                    start_s=float(row["start_s"]),
                    end_s=float(row["end_s"]),
                    t_s=float(row["keyframe_t_s"]),
                    jpeg=data,
                )
            )
    return out


# -- metadata -----------------------------------------------------------------


def get_metadata(tables: StoreTables) -> dict[str, str]:
    rows = tables.metadata.to_arrow().to_pylist()
    return {str(r["key"]): str(r["value"]) for r in rows}


def set_metadata(tables: StoreTables, items: dict[str, str]) -> None:
    """Upsert each key/value into the metadata table."""
    if not items:
        return
    keys = sorted(items.keys())
    quoted = ", ".join(f"'{_escape_sql_str(k)}'" for k in keys)
    tables.metadata.delete(f"key IN ({quoted})")
    tables.metadata.add([{"key": k, "value": str(v)} for k, v in items.items()])


# -- model identifiers (a convenience layer over `metadata`) ------------------

KEY_TEXT_MODEL = "text_embed_model"
KEY_VISION_MODEL = "vision_embed_model"


def set_embedding_models(
    tables: StoreTables,
    *,
    text_embed_model: str,
    vision_embed_model: str,
) -> None:
    """Persist the embedding model identifiers the DB was built with.

    Called once on first ingest. Re-ingest with different model identifiers
    is a higher-level concern handled by the caller.
    """
    set_metadata(
        tables,
        {KEY_TEXT_MODEL: text_embed_model, KEY_VISION_MODEL: vision_embed_model},
    )


def get_embedding_models(tables: StoreTables) -> tuple[str | None, str | None]:
    md = get_metadata(tables)
    return md.get(KEY_TEXT_MODEL), md.get(KEY_VISION_MODEL)


class EmbeddingModelMismatch(RuntimeError):
    """Raised when an ingest requests embedding models that differ from the
    ones the store was originally built with."""


def assert_or_set_embedding_models(
    tables: StoreTables,
    *,
    text_embed_model: str,
    vision_embed_model: str,
    force: bool = False,
) -> None:
    """Record the embedding model identifiers, or reject a mismatch.

    On a fresh store (no identifiers persisted yet) this records the given
    models. On a store that already has identifiers, it raises
    `EmbeddingModelMismatch` if either requested model differs from the stored
    one — writing vectors from a different model into the same fixed-dim
    column would silently corrupt search, since the dimensions can still match.

    `force=True` overrides the check and overwrites the stored identifiers (the
    caller is then responsible for having re-embedded every existing segment,
    e.g. via a full `--force` re-ingest of the whole store).
    """
    stored_text, stored_vision = get_embedding_models(tables)

    if not force and stored_text is not None and stored_text != text_embed_model:
        raise EmbeddingModelMismatch(
            f"store was built with text embedding model {stored_text!r}, "
            f"refusing to ingest with {text_embed_model!r}; re-ingest the whole "
            f"store with --force to switch models"
        )
    if not force and stored_vision is not None and stored_vision != vision_embed_model:
        raise EmbeddingModelMismatch(
            f"store was built with vision embedding model {stored_vision!r}, "
            f"refusing to ingest with {vision_embed_model!r}; re-ingest the whole "
            f"store with --force to switch models"
        )

    if stored_text == text_embed_model and stored_vision == vision_embed_model:
        return

    set_embedding_models(
        tables,
        text_embed_model=text_embed_model,
        vision_embed_model=vision_embed_model,
    )
