from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from itertools import zip_longest
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np
from lancedb.index import FTS, IvfFlat, IvfPq
from PIL import Image

from lance_video import store
from lance_video.config import MAX_FRAMES_PER_SEGMENT
from lance_video.embed_text import E5Embedder
from lance_video.embed_vision import SigLIPEmbedder

logger = logging.getLogger(__name__)

# Names we give the indexes when we create them. `list_indices()` reflects
# these so `info` can report cleanly.
FTS_INDEX_NAME = "text_idx"
TEXT_VEC_INDEX_NAME = "text_embedding_idx"
VISUAL_VEC_INDEX_NAME = "visual_embedding_idx"
FRAMES_VEC_INDEX_NAME = "frames_visual_embedding_idx"
CARDS_FTS_INDEX_NAME = "cards_text_idx"
CARDS_VEC_INDEX_NAME = "cards_text_embedding_idx"

# This module plumbs the text / visual / multi search modes over LanceDB.


# -- result types -------------------------------------------------------------


@dataclass
class SearchHit:
    segment_id: str
    video_id: str
    source_path: str
    relative_path: str
    idx: int
    start_s: float
    end_s: float
    text: str
    score: float
    # What the segment is about; empty for fixed-length segments.
    title: str = ""
    summary: str = ""
    # What is seen, from the segment's scene card; empty without one.
    description: str = ""
    components: dict[str, float] = field(default_factory=dict)
    # Timestamp of the frame that matched, for hits found by visual similarity.
    frame_t_s: float | None = None

    def deep_link(self) -> str:
        """A file://...#t=start,end URL the CLI prints."""
        encoded = quote(self.source_path, safe="/:")
        return f"file://{encoded}#t={self.start_s:.1f},{self.end_s:.1f}"

    def time_range(self) -> str:
        return format_time_range(self.start_s, self.end_s)


def format_timestamp(seconds: float) -> str:
    """`754.5` → `'00:12:34'`. Used in the CLI's per-hit output line."""
    total = int(max(0.0, float(seconds)))
    h, rem = divmod(total, 3600)
    m, sec = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{sec:02d}"


def format_time_range(start_s: float, end_s: float) -> str:
    return f"{format_timestamp(start_s)}–{format_timestamp(end_s)}"


# -- low-level helpers --------------------------------------------------------


def _vector_search(
    table: Any,
    column: str,
    qvec: np.ndarray,
    limit: int,
    sql_filter: str | None,
) -> list[dict[str, Any]]:
    builder = table.search(qvec.astype(np.float32), vector_column_name=column).metric("cosine")
    if sql_filter:
        builder = builder.where(sql_filter)
    rows: list[dict[str, Any]] = builder.limit(limit).to_arrow().to_pylist()
    return rows


def _visual_search(
    tables: store.StoreTables, qvec: np.ndarray, limit: int, sql_filter: str | None
) -> list[dict[str, Any]]:
    """Rank segments by their best-matching frame.

    Combines each segment's main keyframe with any extra sampled frames, keeping
    one row per segment whose `keyframe_t_s` is the frame that matched.
    """
    rows = _vector_search(tables.segments, "visual_embedding", qvec, limit, sql_filter)
    if tables.frames.count_rows() > 0:
        # Up to this many extra frames can belong to one segment, so this always
        # reaches at least `limit` distinct segments.
        fetch = limit * (MAX_FRAMES_PER_SEGMENT - 1)
        rows += _vector_search(tables.frames, "visual_embedding", qvec, fetch, sql_filter)
    return _first_per_segment(sorted(rows, key=lambda r: float(r["_distance"])))[:limit]


def _fts_search(
    table: Any,
    query: str,
    limit: int,
    sql_filter: str | None,
) -> list[dict[str, Any]]:
    builder = table.search(query, query_type="fts")
    if sql_filter:
        builder = builder.where(sql_filter)
    rows: list[dict[str, Any]] = builder.limit(limit).to_arrow().to_pylist()
    return rows


@dataclass(frozen=True)
class _Scope:
    """What a search may return: SQL for each kind of table, or None for everything."""

    segments: str | None = None  # also for `frames`, which has the same columns
    cards: str | None = None


def _scope(tables: store.StoreTables, sql_filter: str | None, card_filter: str | None) -> _Scope:
    """Turn filters on segments and on scene cards into ones each table can run."""
    if card_filter:
        ids = store.in_filter("segment_id", store.find_segment_ids(tables.scene_cards, card_filter))
        sql_filter = f"({sql_filter}) AND {ids}" if sql_filter else ids
    if not sql_filter or tables.scene_cards.count_rows() == 0:
        return _Scope(sql_filter)
    # Cards lack most of the columns that a filter on segments can name.
    allowed = store.find_segment_ids(tables.segments, sql_filter)
    return _Scope(sql_filter, store.in_filter("segment_id", allowed))


def _with_segments(
    tables: store.StoreTables, card_rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Swap each scene card found for its segment, keeping the order and distance."""
    if not card_rows:
        return []
    ids = [r["segment_id"] for r in card_rows]
    found = (
        tables.segments.search()
        .where(store.in_filter("segment_id", ids))
        .select(["segment_id", "video_id", "idx", "start_s", "end_s", "text"])
        .limit(len(ids))
        .to_arrow()
        .to_pylist()
    )
    segments = {r["segment_id"]: r for r in found}
    return [
        {**segments[r["segment_id"]], "_distance": r.get("_distance")}
        for r in card_rows
        if r["segment_id"] in segments
    ]


def _meaning_search(
    tables: store.StoreTables, qvec: np.ndarray, limit: int, scope: _Scope
) -> list[dict[str, Any]]:
    """Rank segments by how close their speech or their scene card is to the query.

    Whichever is closer counts, once. Cards are no closer to queries in general than
    speech is, so this alone barely moves segments without a card.
    """
    rows = _vector_search(tables.segments, "text_embedding", qvec, limit, scope.segments)
    if tables.scene_cards.count_rows() > 0:
        cards = _vector_search(tables.scene_cards, "text_embedding", qvec, limit, scope.cards)
        rows = sorted(rows + _with_segments(tables, cards), key=lambda r: float(r["_distance"]))
    return _first_per_segment(rows)[:limit]


def _word_search(
    tables: store.StoreTables, query: str, limit: int, scope: _Scope
) -> list[dict[str, Any]]:
    """Rank segments by the query's words, in their speech or their scene card.

    Word scores from two tables can't be compared, so the two rankings take turns and
    a segment keeps its better place. Where only some segments have cards, this favors
    those that do. A missing index leaves out that ranking.
    """
    speech: list[dict[str, Any]] = []
    cards: list[dict[str, Any]] = []
    try:
        speech = _fts_search(tables.segments, query, limit, scope.segments)
    except Exception as exc:  # noqa: BLE001 - want to fall back rather than fail the whole search
        logger.warning("FTS unavailable, falling back to vector-only text search: %s", exc)
    if tables.scene_cards.count_rows() > 0:
        try:
            cards = _with_segments(
                tables, _fts_search(tables.scene_cards, query, limit, scope.cards)
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("no word index on scene cards; run reindex: %s", exc)
    turns = [r for pair in zip_longest(speech, cards) for r in pair if r is not None]
    return _first_per_segment(turns)[:limit]


def _first_per_segment(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    best: dict[str, dict[str, Any]] = {}
    for row in rows:
        best.setdefault(row["segment_id"], row)
    return list(best.values())


def _rrf_fuse(
    ranked_lists: list[list[dict[str, Any]]],
    *,
    weights: list[float] | None = None,
    k: int = 60,
    limit: int,
    labels: tuple[str, ...] | None = None,
) -> list[tuple[str, float, dict[str, float]]]:
    """Reciprocal-rank-fuse `ranked_lists` keyed on `segment_id`.

    Each list is treated as a ranking (rank 0 = best). The contribution from
    list `i` for an item at rank `r` is `weights[i] / (k + r + 1)`. Items not
    in a list contribute 0 from that list. Returns the top-`limit` items as
    `(segment_id, fused_score, per_label_components)`.

    `k=60` is the convention from the original RRF paper; `weights` defaults
    to equal. `labels` provides names for the per-source score keys (e.g.
    `("vector", "fts")`); without them keys are `src_0`, `src_1`, ...
    """
    n = len(ranked_lists)
    if weights is None:
        weights = [1.0] * n
    if len(weights) != n:
        raise ValueError(f"weights length {len(weights)} != lists length {n}")
    if labels is not None and len(labels) != n:
        raise ValueError(f"labels length {len(labels)} != lists length {n}")
    if limit <= 0:
        return []
    label_names = labels if labels is not None else tuple(f"src_{i}" for i in range(n))

    scores: dict[str, float] = {}
    components: dict[str, dict[str, float]] = {}
    for label, rows, w in zip(label_names, ranked_lists, weights, strict=True):
        if w <= 0.0:
            continue
        for rank, row in enumerate(rows):
            sid = row["segment_id"]
            contribution = w / (k + rank + 1)
            scores[sid] = scores.get(sid, 0.0) + contribution
            components.setdefault(sid, {})[label] = contribution

    items = sorted(scores.items(), key=lambda kv: -kv[1])[:limit]
    return [(sid, score, components[sid]) for sid, score in items]


def _fetch_video_index(
    tables: store.StoreTables, rows: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """Resolve the `videos` rows referenced by `rows`, keyed by video_id.

    Each gets a `topics` list with what its segments are about, if known, and the
    `descriptions` of these rows' segments that have a scene card.

    Only the videos actually referenced by the current result set are read,
    rather than scanning the entire `videos` table on every query.
    """
    ids = {r["video_id"] for r in rows}
    topics = store.get_topics(tables, ids)
    videos = store.get_videos_by_ids(tables, ids)
    descriptions = store.get_card_descriptions(tables, {r["segment_id"] for r in rows})
    return {
        vid: {**row, "topics": topics.get(vid, []), "descriptions": descriptions}
        for vid, row in videos.items()
    }


def _hit_from_row(
    row: dict[str, Any],
    *,
    videos: dict[str, dict[str, Any]],
    score: float,
    components: dict[str, float] | None = None,
    frame_t_s: float | None = None,
) -> SearchHit:
    video = videos.get(row["video_id"], {})
    topics = video.get("topics", [])
    idx = int(row["idx"])
    topic = topics[idx] if idx < len(topics) else store.Topic("", "")
    return SearchHit(
        segment_id=row["segment_id"],
        video_id=row["video_id"],
        source_path=str(video.get("source_path", "")),
        relative_path=str(video.get("relative_path", "")),
        idx=idx,
        start_s=float(row["start_s"]),
        end_s=float(row["end_s"]),
        text=str(row.get("text") or ""),
        title=topic.title,
        summary=topic.summary,
        description=video.get("descriptions", {}).get(row["segment_id"], ""),
        score=score,
        components=components or {},
        frame_t_s=frame_t_s,
    )


def _cosine_similarity_from_distance(distance: float) -> float:
    """LanceDB returns `_distance` in [0, 2] for cosine on unit vectors.
    Convert back to cosine similarity in [-1, 1]."""
    return 1.0 - float(distance)


def _normalize_fused_scores(
    fused: list[tuple[str, float, dict[str, float]]],
) -> list[tuple[str, float, dict[str, float]]]:
    """Rescale RRF fused scores into `(0, 1]` by dividing by the max.

    Raw RRF scores are rank-derived and tiny (e.g. ~0.01–0.03), which makes
    them look far worse than the cosine similarities the single-source search
    paths surface even when they're the top result. Dividing by the max puts
    the best hit at `1.0` and keeps the relative gaps between hits, so the
    `score` field is comparable across search modes for display. The raw
    per-source contributions are preserved untouched in `components`.
    """
    if not fused:
        return fused
    top = max(score for _, score, _ in fused)
    if top <= 0.0:
        return fused
    return [(sid, score / top, comp) for sid, score, comp in fused]


# -- search modes -------------------------------------------------------------


def search_text(
    tables: store.StoreTables,
    text_embedder: E5Embedder,
    query: str,
    *,
    limit: int = 10,
    sql_filter: str | None = None,
    card_filter: str | None = None,
) -> list[SearchHit]:
    """e5 vector search + FTS BM25 over speech and scene cards, fused via RRF.

    `card_filter` is SQL on `scene_cards` (see `store.card_filter_sql`); segments
    without a card never pass it.

    This is "hybrid" retrieval. We implement it as two separate searches
    fused with RRF rather than going through LanceDB's `query_type='hybrid'`
    so we get consistent behavior regardless of which indexes exist.
    """
    if limit < 1:
        raise ValueError(f"limit must be >= 1, got {limit}")
    qvec = text_embedder.encode_query(query)
    scope = _scope(tables, sql_filter, card_filter)
    vec_rows = _meaning_search(tables, qvec, limit * 3, scope)
    fts_rows = _word_search(tables, query, limit * 3, scope)

    videos = _fetch_video_index(tables, vec_rows + fts_rows)
    rows_by_sid: dict[str, dict[str, Any]] = {r["segment_id"]: r for r in vec_rows + fts_rows}

    if fts_rows:
        fused = _normalize_fused_scores(
            _rrf_fuse(
                [vec_rows, fts_rows],
                weights=[0.5, 0.5],
                limit=limit,
                labels=("vector", "fts"),
            )
        )
        return [
            _hit_from_row(rows_by_sid[sid], videos=videos, score=score, components=components)
            for sid, score, components in fused
        ]

    return [
        _hit_from_row(
            r,
            videos=videos,
            score=_cosine_similarity_from_distance(r.get("_distance", 1.0)),
            components={"vector": _cosine_similarity_from_distance(r.get("_distance", 1.0))},
        )
        for r in vec_rows[:limit]
    ]


def search_visual(
    tables: store.StoreTables,
    vision_embedder: SigLIPEmbedder,
    *,
    query: str | None = None,
    image: Image.Image | bytes | Path | None = None,
    limit: int = 10,
    sql_filter: str | None = None,
    card_filter: str | None = None,
) -> list[SearchHit]:
    """Cross-modal SigLIP search against `visual_embedding`.

    Exactly one of `query` (a text string, encoded with the SigLIP text tower)
    or `image` (a PIL image / bytes / path, encoded with the SigLIP image
    tower) must be supplied.
    """
    if limit < 1:
        raise ValueError(f"limit must be >= 1, got {limit}")
    if (query is None) == (image is None):
        raise ValueError("provide exactly one of `query` or `image`")

    if image is not None:
        if isinstance(image, Path):
            image = image.read_bytes()
        qvec = vision_embedder.encode_image(image)
    else:
        assert query is not None
        qvec = vision_embedder.encode_text(query)

    rows = _visual_search(tables, qvec, limit, _scope(tables, sql_filter, card_filter).segments)
    videos = _fetch_video_index(tables, rows)
    return [
        _hit_from_row(
            r,
            videos=videos,
            score=_cosine_similarity_from_distance(r.get("_distance", 1.0)),
            components={"visual": _cosine_similarity_from_distance(r.get("_distance", 1.0))},
            frame_t_s=float(r["keyframe_t_s"]),
        )
        for r in rows
    ]


def search_multi(
    tables: store.StoreTables,
    text_embedder: E5Embedder,
    vision_embedder: SigLIPEmbedder,
    query: str,
    *,
    limit: int = 10,
    visual_weight: float = 0.4,
    sql_filter: str | None = None,
    card_filter: str | None = None,
) -> list[SearchHit]:
    """Weighted RRF blend of text-mode and visual-mode rankings.

    `visual_weight` is the weight given to the SigLIP-text→frame ranking;
    `1 - visual_weight` is the weight on the e5-text→text ranking. The
    default is 0.4.
    """
    if limit < 1:
        raise ValueError(f"limit must be >= 1, got {limit}")
    if not 0.0 <= visual_weight <= 1.0:
        raise ValueError(f"visual_weight {visual_weight} must be in [0, 1]")

    text_weight = 1.0 - visual_weight
    scope = _scope(tables, sql_filter, card_filter)
    text_rows: list[dict[str, Any]] = []
    vis_rows: list[dict[str, Any]] = []
    if text_weight > 0.0:
        text_qvec = text_embedder.encode_query(query)
        text_rows = _meaning_search(tables, text_qvec, limit * 3, scope)
    if visual_weight > 0.0:
        vis_qvec = vision_embedder.encode_text(query)
        vis_rows = _visual_search(tables, vis_qvec, limit * 3, scope.segments)

    fused = _normalize_fused_scores(
        _rrf_fuse(
            [text_rows, vis_rows],
            weights=[text_weight, visual_weight],
            limit=limit,
            labels=("text", "visual"),
        )
    )
    videos = _fetch_video_index(tables, text_rows + vis_rows)
    rows_by_sid: dict[str, dict[str, Any]] = {r["segment_id"]: r for r in text_rows + vis_rows}
    frame_times = {r["segment_id"]: float(r["keyframe_t_s"]) for r in vis_rows}
    return [
        _hit_from_row(
            rows_by_sid[sid],
            videos=videos,
            score=score,
            components=components,
            frame_t_s=frame_times.get(sid),
        )
        for sid, score, components in fused
    ]


# -- index management ---------------------------------------------------------


@dataclass
class IndexStatus:
    fts_text: str
    vec_text: str
    vec_visual: str
    vec_frames: str = "skipped (no extra frames)"
    fts_cards: str = "skipped (no scene cards)"
    vec_cards: str = "skipped (no scene cards)"


# IVF index training (kmeans + PQ codebook) needs a floor of rows; below this
# LanceDB refuses. We check the row count up front and report `skipped` rather
# than relying on the wording of the exception LanceDB would otherwise raise.
_MIN_VECTOR_INDEX_ROWS = 256


def _existing_index_names(table: Any) -> set[str]:
    """Names of indexes already present on `table`."""
    try:
        return {getattr(idx, "name", "") or "" for idx in table.list_indices()}
    except Exception as exc:  # noqa: BLE001 - treat an unreadable index list as "none"
        logger.warning("could not list existing indexes: %s", exc)
        return set()


def ensure_indexes(tables: store.StoreTables, *, replace: bool = False) -> IndexStatus:
    """Build (or rebuild) the segment indexes the search paths benefit from.

    - FTS on `text` is required for the hybrid text path's BM25 leg.
    - Vector indexes on `text_embedding` / `visual_embedding` speed up search
      on large tables but aren't required — brute-force search works on
      unindexed columns.

    Status is decided from observable state — which indexes already exist
    (`list_indices`) and the row count — rather than by parsing the text of
    LanceDB exceptions, so a wording change in a future LanceDB release can't
    silently mislabel an existing index or a genuine failure. Below
    `_MIN_VECTOR_INDEX_ROWS` rows the vector index build is reported as skipped
    so search still works. With `replace`, existing indexes are dropped and
    rebuilt; otherwise they're left alone.
    """
    segments = tables.segments
    existing = _existing_index_names(segments)

    # FTS — works on any row count.
    fts_status = _ensure_fts_index(segments, FTS_INDEX_NAME, existing, replace=replace)
    vec_text_status = _ensure_vector_index(
        segments, "text_embedding", TEXT_VEC_INDEX_NAME, existing, replace=replace
    )
    vec_visual_status = _ensure_vector_index(
        segments, "visual_embedding", VISUAL_VEC_INDEX_NAME, existing, replace=replace
    )
    status = IndexStatus(
        fts_text=fts_status, vec_text=vec_text_status, vec_visual=vec_visual_status
    )
    if tables.frames.count_rows() > 0:
        status.vec_frames = _ensure_vector_index(
            tables.frames,
            "visual_embedding",
            FRAMES_VEC_INDEX_NAME,
            _existing_index_names(tables.frames),
            replace=replace,
        )
    if tables.scene_cards.count_rows() > 0:
        cards = tables.scene_cards
        existing = _existing_index_names(cards)
        status.fts_cards = _ensure_fts_index(cards, CARDS_FTS_INDEX_NAME, existing, replace=replace)
        status.vec_cards = _ensure_vector_index(
            cards, "text_embedding", CARDS_VEC_INDEX_NAME, existing, replace=replace
        )
    return status


def _ensure_fts_index(table: Any, index_name: str, existing: set[str], *, replace: bool) -> str:
    """Build the word index on `text` if needed and return its status text."""
    if index_name in existing and not replace:
        return "exists"
    try:
        table.create_index("text", config=FTS(), replace=replace, name=index_name)
        return "ok"
    except Exception as exc:  # noqa: BLE001
        logger.warning("FTS index build failed: %s", exc)
        return f"skipped: {exc}"


def _ensure_vector_index(
    table: Any, column: str, index_name: str, existing: set[str], *, replace: bool
) -> str:
    """Build one vector index if needed and return its status text."""
    if index_name in existing and not replace:
        return "exists"
    n = table.count_rows()
    if n < _MIN_VECTOR_INDEX_ROWS:
        return f"skipped (need >= {_MIN_VECTOR_INDEX_ROWS} rows; have {n})"
    # IVF_FLAT for small N, IVF_PQ for large; num_partitions = max(2, sqrt(n)).
    num_partitions = max(2, int(math.sqrt(n)))
    config = (
        IvfFlat(distance_type="cosine", num_partitions=num_partitions)
        if n < 100_000
        else IvfPq(distance_type="cosine", num_partitions=num_partitions)
    )
    try:
        table.create_index(column, config=config, replace=replace, name=index_name)
        return "ok"
    except Exception as exc:  # noqa: BLE001 - residual unexpected failure
        logger.warning("vector index on %s failed: %s", column, exc)
        return f"skipped: {exc}"


# -- info ---------------------------------------------------------------------


@dataclass
class DBInfo:
    db_path: str
    videos: int
    segments: int
    text_embed_model: str | None
    vision_embed_model: str | None
    segment_indexes: list[str]
    frames: int = 0  # every sampled frame, including each segment's main keyframe
    semantic_videos: int = 0
    mind_maps: int = 0
    scene_cards: int = 0


def db_info(tables: store.StoreTables, *, db_path: Path | str | None = None) -> DBInfo:
    text_model, vision_model = store.get_embedding_models(tables)
    seg_indices_raw = tables.segments.list_indices()
    seg_indices = [_index_label(i) for i in seg_indices_raw]
    n_segments = int(tables.segments.count_rows())
    return DBInfo(
        db_path=str(db_path) if db_path else "",
        videos=int(tables.videos.count_rows()),
        segments=n_segments,
        text_embed_model=text_model,
        vision_embed_model=vision_model,
        segment_indexes=seg_indices,
        frames=n_segments + int(tables.frames.count_rows()),
        semantic_videos=int(tables.timelines.count_rows("segment_strategy = 'semantic'")),
        mind_maps=int(tables.mind_maps.count_rows()),
        scene_cards=int(tables.scene_cards.count_rows()),
    )


def _index_label(idx: Any) -> str:
    name = getattr(idx, "name", "") or ""
    columns = getattr(idx, "columns", None) or []
    cols = ",".join(str(c) for c in columns)
    if name and cols:
        return f"{name} on {cols}"
    return name or cols or repr(idx)
