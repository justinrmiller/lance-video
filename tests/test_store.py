from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from lance_video.schema import (
    FRAMES_TABLE,
    METADATA_TABLE,
    SEGMENTS_TABLE,
    TEXT_EMBED_DIM,
    VIDEOS_TABLE,
    VISION_EMBED_DIM,
)
from lance_video.store import (
    EmbeddingModelMismatch,
    FrameRow,
    SegmentRow,
    VideoRow,
    _list_table_names,
    assert_or_set_embedding_models,
    connect,
    count_segments_for_video,
    delete_video,
    ensure_tables,
    get_embedding_models,
    get_metadata,
    get_segments_for_video,
    get_video,
    get_videos_by_ids,
    read_segment_blob,
    read_video_keyframes,
    segment_id_for,
    set_embedding_models,
    set_metadata,
    stored_frames_per_segment,
    upsert_frames,
    upsert_segments,
    upsert_video,
    video_id_for_path,
)

# -- ids ---------------------------------------------------------------------


def test_video_id_stable_for_same_path(tmp_path: Path) -> None:
    p = tmp_path / "a.mp4"
    p.write_bytes(b"x")
    assert video_id_for_path(p) == video_id_for_path(p)


def test_video_id_differs_for_different_paths(tmp_path: Path) -> None:
    p1 = tmp_path / "a.mp4"
    p2 = tmp_path / "b.mp4"
    p1.write_bytes(b"x")
    p2.write_bytes(b"x")
    assert video_id_for_path(p1) != video_id_for_path(p2)


def test_video_id_length() -> None:
    vid = video_id_for_path(Path("/tmp/whatever.mp4"))
    assert len(vid) == 16
    int(vid, 16)  # must be valid hex


def test_segment_id_format() -> None:
    assert segment_id_for("abc123", 7) == "abc123:000007"


# -- helpers -----------------------------------------------------------------


def _random_vec(dim: int, rng: np.random.Generator) -> list[float]:
    return rng.standard_normal(dim).astype(np.float32).tolist()


def _make_video_row(video_id: str, *, segment_seconds: float = 2.0) -> VideoRow:
    return VideoRow(
        video_id=video_id,
        source_path=f"/abs/{video_id}.mp4",
        relative_path=f"{video_id}.mp4",
        duration_s=10.0,
        fps=30.0,
        width=320,
        height=240,
        codec="h264",
        size_bytes=12345,
        ingested_at=datetime.now(UTC),
        segment_seconds=segment_seconds,
        overlap_seconds=0.0,
        transcript_full="hello world",
    )


def _make_segment_row(
    video_id: str, idx: int, rng: np.random.Generator, *, clip_payload: bytes | None = None
) -> SegmentRow:
    payload = clip_payload if clip_payload is not None else f"clip-{video_id}-{idx}".encode() * 50
    return SegmentRow(
        segment_id=segment_id_for(video_id, idx),
        video_id=video_id,
        idx=idx,
        start_s=float(idx * 2),
        end_s=float((idx + 1) * 2),
        keyframe_t_s=float(idx * 2 + 1),
        text=f"text for segment {idx}",
        text_embedding=_random_vec(TEXT_EMBED_DIM, rng),
        visual_embedding=_random_vec(VISION_EMBED_DIM, rng),
        clip_bytes=payload,
        keyframe_jpeg=f"jpeg-{video_id}-{idx}".encode(),
    )


# -- ensure_tables -----------------------------------------------------------


def test_ensure_tables_creates_all(tmp_path: Path) -> None:
    db = connect(tmp_path / "db")
    ensure_tables(db)
    names = set(_list_table_names(db))
    assert {VIDEOS_TABLE, SEGMENTS_TABLE, FRAMES_TABLE, METADATA_TABLE}.issubset(names)


def test_ensure_tables_is_idempotent(tmp_path: Path) -> None:
    db_path = tmp_path / "db"
    db = connect(db_path)
    t1 = ensure_tables(db)
    rng = np.random.default_rng(0)
    vid = "0123456789abcdef"
    upsert_video(t1, _make_video_row(vid))
    upsert_segments(t1, [_make_segment_row(vid, 0, rng)])

    # Re-open and re-ensure: the data must still be there.
    db2 = connect(db_path)
    t2 = ensure_tables(db2)
    assert t2.videos.count_rows() == 1
    assert t2.segments.count_rows() == 1


# -- video upsert ------------------------------------------------------------


def test_upsert_video_replaces_existing(tmp_path: Path) -> None:
    tables = ensure_tables(connect(tmp_path / "db"))
    vid = "deadbeefdeadbeef"
    upsert_video(tables, _make_video_row(vid, segment_seconds=2.0))
    upsert_video(tables, _make_video_row(vid, segment_seconds=5.0))
    assert tables.videos.count_rows() == 1
    row = get_video(tables, vid)
    assert row is not None
    assert row["segment_seconds"] == pytest.approx(5.0)


def test_get_video_returns_none_when_missing(tmp_path: Path) -> None:
    tables = ensure_tables(connect(tmp_path / "db"))
    assert get_video(tables, "missingmissing") is None


# -- segments upsert ---------------------------------------------------------


def test_segment_roundtrip_preserves_vectors_and_blobs(tmp_path: Path) -> None:
    tables = ensure_tables(connect(tmp_path / "db"))
    rng = np.random.default_rng(42)
    vid = "abcdef0123456789"
    payload = b"a deterministic clip payload " * 32
    row = _make_segment_row(vid, 0, rng, clip_payload=payload)
    expected_text = list(row.text_embedding)
    expected_visual = list(row.visual_embedding)
    expected_jpeg = row.keyframe_jpeg

    upsert_segments(tables, [row])
    seg_rows = get_segments_for_video(tables, vid)
    assert len(seg_rows) == 1
    seg = seg_rows[0]

    assert seg["segment_id"] == row.segment_id
    assert seg["text_embedding"] == pytest.approx(expected_text, abs=1e-6)
    assert seg["visual_embedding"] == pytest.approx(expected_visual, abs=1e-6)

    # Blob columns come back as descriptors via standard reads; resolve them.
    assert read_segment_blob(tables, row.segment_id, "clip_bytes") == payload
    assert read_segment_blob(tables, row.segment_id, "keyframe_jpeg") == expected_jpeg


def test_upsert_segments_replaces_by_video_id(tmp_path: Path) -> None:
    tables = ensure_tables(connect(tmp_path / "db"))
    rng = np.random.default_rng(1)
    vid = "1111222233334444"

    upsert_segments(tables, [_make_segment_row(vid, i, rng) for i in range(3)])
    assert tables.segments.count_rows() == 3

    # Re-ingesting with two new segments must replace the old three.
    upsert_segments(tables, [_make_segment_row(vid, i, rng) for i in range(2)])
    rows = get_segments_for_video(tables, vid)
    assert len(rows) == 2
    assert {r["idx"] for r in rows} == {0, 1}


def test_upsert_segments_does_not_touch_other_videos(tmp_path: Path) -> None:
    tables = ensure_tables(connect(tmp_path / "db"))
    rng = np.random.default_rng(2)
    a, b = "aaaa1111aaaa1111", "bbbb2222bbbb2222"
    upsert_segments(tables, [_make_segment_row(a, i, rng) for i in range(2)])
    upsert_segments(tables, [_make_segment_row(b, i, rng) for i in range(3)])
    assert tables.segments.count_rows() == 5
    # Re-upsert just A — B's rows must survive untouched.
    upsert_segments(tables, [_make_segment_row(a, 0, rng)])
    assert len(get_segments_for_video(tables, a)) == 1
    assert len(get_segments_for_video(tables, b)) == 3


def test_empty_upsert_is_noop(tmp_path: Path) -> None:
    tables = ensure_tables(connect(tmp_path / "db"))
    rng = np.random.default_rng(3)
    upsert_segments(tables, [_make_segment_row("xxxx", 0, rng)])
    n = upsert_segments(tables, [])
    assert n == 0
    assert tables.segments.count_rows() == 1


def test_segment_row_rejects_wrong_text_dim() -> None:
    with pytest.raises(ValueError, match="text_embedding"):
        SegmentRow(
            segment_id="x:000000",
            video_id="x",
            idx=0,
            start_s=0.0,
            end_s=1.0,
            keyframe_t_s=0.5,
            text="",
            text_embedding=[0.0] * (TEXT_EMBED_DIM - 1),
            visual_embedding=[0.0] * VISION_EMBED_DIM,
            clip_bytes=b"",
            keyframe_jpeg=b"",
        )


def test_segment_row_rejects_wrong_visual_dim() -> None:
    with pytest.raises(ValueError, match="visual_embedding"):
        SegmentRow(
            segment_id="x:000000",
            video_id="x",
            idx=0,
            start_s=0.0,
            end_s=1.0,
            keyframe_t_s=0.5,
            text="",
            text_embedding=[0.0] * TEXT_EMBED_DIM,
            visual_embedding=[0.0] * (VISION_EMBED_DIM + 1),
            clip_bytes=b"",
            keyframe_jpeg=b"",
        )


# -- delete ------------------------------------------------------------------


def test_delete_video_removes_segments_too(tmp_path: Path) -> None:
    tables = ensure_tables(connect(tmp_path / "db"))
    rng = np.random.default_rng(4)
    vid = "9999888877776666"
    upsert_video(tables, _make_video_row(vid))
    upsert_segments(tables, [_make_segment_row(vid, i, rng) for i in range(3)])
    assert tables.videos.count_rows() == 1
    assert tables.segments.count_rows() == 3

    delete_video(tables, vid)
    assert tables.videos.count_rows() == 0
    assert tables.segments.count_rows() == 0


# -- metadata ----------------------------------------------------------------


def test_metadata_set_and_get(tmp_path: Path) -> None:
    tables = ensure_tables(connect(tmp_path / "db"))
    set_metadata(tables, {"a": "1", "b": "two"})
    assert get_metadata(tables) == {"a": "1", "b": "two"}


def test_metadata_set_is_upsert(tmp_path: Path) -> None:
    tables = ensure_tables(connect(tmp_path / "db"))
    set_metadata(tables, {"text_embed_model": "v1"})
    set_metadata(tables, {"text_embed_model": "v2", "extra": "hello"})
    md = get_metadata(tables)
    assert md["text_embed_model"] == "v2"
    assert md["extra"] == "hello"


def test_embedding_models_helpers(tmp_path: Path) -> None:
    tables = ensure_tables(connect(tmp_path / "db"))
    assert get_embedding_models(tables) == (None, None)
    set_embedding_models(tables, text_embed_model="intfloat/foo", vision_embed_model="google/bar")
    assert get_embedding_models(tables) == ("intfloat/foo", "google/bar")


# -- embedding-model guard ---------------------------------------------------


def test_assert_or_set_records_on_fresh_store(tmp_path: Path) -> None:
    tables = ensure_tables(connect(tmp_path / "db"))
    assert_or_set_embedding_models(tables, text_embed_model="text-a", vision_embed_model="vis-a")
    assert get_embedding_models(tables) == ("text-a", "vis-a")


def test_assert_or_set_allows_matching_models(tmp_path: Path) -> None:
    tables = ensure_tables(connect(tmp_path / "db"))
    set_embedding_models(tables, text_embed_model="text-a", vision_embed_model="vis-a")
    # Same ids: no error, no change.
    assert_or_set_embedding_models(tables, text_embed_model="text-a", vision_embed_model="vis-a")
    assert get_embedding_models(tables) == ("text-a", "vis-a")


def test_assert_or_set_rejects_text_mismatch(tmp_path: Path) -> None:
    tables = ensure_tables(connect(tmp_path / "db"))
    set_embedding_models(tables, text_embed_model="text-a", vision_embed_model="vis-a")
    with pytest.raises(EmbeddingModelMismatch, match="text"):
        assert_or_set_embedding_models(
            tables, text_embed_model="text-b", vision_embed_model="vis-a"
        )
    # Stored ids must be left untouched by the rejected call.
    assert get_embedding_models(tables) == ("text-a", "vis-a")


def test_assert_or_set_rejects_vision_mismatch(tmp_path: Path) -> None:
    tables = ensure_tables(connect(tmp_path / "db"))
    set_embedding_models(tables, text_embed_model="text-a", vision_embed_model="vis-a")
    with pytest.raises(EmbeddingModelMismatch, match="vision"):
        assert_or_set_embedding_models(
            tables, text_embed_model="text-a", vision_embed_model="vis-b"
        )


def test_assert_or_set_force_overwrites(tmp_path: Path) -> None:
    tables = ensure_tables(connect(tmp_path / "db"))
    set_embedding_models(tables, text_embed_model="text-a", vision_embed_model="vis-a")
    assert_or_set_embedding_models(
        tables, text_embed_model="text-b", vision_embed_model="vis-b", force=True
    )
    assert get_embedding_models(tables) == ("text-b", "vis-b")


# -- scoped video/segment reads ----------------------------------------------


def test_get_videos_by_ids_scopes_to_requested(tmp_path: Path) -> None:
    tables = ensure_tables(connect(tmp_path / "db"))
    for vid in ("aaaa1111aaaa1111", "bbbb2222bbbb2222", "cccc3333cccc3333"):
        upsert_video(tables, _make_video_row(vid))
    got = get_videos_by_ids(tables, ["aaaa1111aaaa1111", "cccc3333cccc3333", "aaaa1111aaaa1111"])
    assert set(got) == {"aaaa1111aaaa1111", "cccc3333cccc3333"}


def test_get_videos_by_ids_empty(tmp_path: Path) -> None:
    tables = ensure_tables(connect(tmp_path / "db"))
    assert get_videos_by_ids(tables, []) == {}


def test_count_segments_for_video(tmp_path: Path) -> None:
    tables = ensure_tables(connect(tmp_path / "db"))
    rng = np.random.default_rng(7)
    vid = "dddd4444dddd4444"
    upsert_segments(tables, [_make_segment_row(vid, i, rng) for i in range(4)])
    assert count_segments_for_video(tables, vid) == 4
    assert count_segments_for_video(tables, "missingmissing00") == 0


def test_read_segment_blob_missing_id_raises(tmp_path: Path) -> None:
    tables = ensure_tables(connect(tmp_path / "db"))
    with pytest.raises(KeyError):
        read_segment_blob(tables, "nope:000000", "clip_bytes")


def test_read_video_keyframes_ordered_scoped_and_skips_empty(tmp_path: Path) -> None:
    tables = ensure_tables(connect(tmp_path / "db"))
    rng = np.random.default_rng(3)
    vid, other = "aaaa0000aaaa0000", "bbbb0000bbbb0000"
    rows = [_make_segment_row(vid, i, rng) for i in (2, 0, 3, 1)]
    for row in rows:
        row.keyframe_jpeg = b"" if row.idx == 1 else f"jpeg-{row.idx}".encode()
    upsert_segments(tables, [*rows, _make_segment_row(other, 0, rng)])

    frames = read_video_keyframes(tables, vid)
    assert [(f.idx, f.jpeg) for f in frames] == [
        (0, b"jpeg-0"),
        (2, b"jpeg-2"),
        (3, b"jpeg-3"),
    ]
    assert frames[0].segment_id == segment_id_for(vid, 0)
    assert read_video_keyframes(tables, "missing") == []


def test_blob_reads_survive_concurrent_delete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A re-ingest deleting rows mid-read must not raise on stale row ids."""
    tables = ensure_tables(connect(tmp_path / "db"))
    rng = np.random.default_rng(5)
    vid = "cccc0000cccc0000"
    upsert_segments(tables, [_make_segment_row(vid, i, rng) for i in range(3)])
    orig_to_lance = tables.segments.to_lance

    def _delete_after_snapshot() -> object:
        ds = orig_to_lance()
        delete_video(tables, vid)
        return ds

    monkeypatch.setattr(tables.segments, "to_lance", _delete_after_snapshot)
    assert [f.idx for f in read_video_keyframes(tables, vid)] == [0, 1, 2]

    upsert_segments(tables, [_make_segment_row(vid, 0, rng, clip_payload=b"clip")])
    assert read_segment_blob(tables, segment_id_for(vid, 0), "clip_bytes") == b"clip"


def test_read_segment_blob_rejects_non_blob_column(tmp_path: Path) -> None:
    tables = ensure_tables(connect(tmp_path / "db"))
    with pytest.raises(ValueError):
        read_segment_blob(tables, "any:000000", "text")


def test_set_metadata_empty_is_noop(tmp_path: Path) -> None:
    tables = ensure_tables(connect(tmp_path / "db"))
    v_before = tables.metadata.version
    set_metadata(tables, {})
    assert tables.metadata.version == v_before
    assert get_metadata(tables) == {}


def test_read_segment_blob_missing_or_none_blob_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tables = ensure_tables(connect(tmp_path / "db"))
    rng = np.random.default_rng(11)
    row = _make_segment_row("eeee5555eeee5555", 0, rng)
    upsert_segments(tables, [row])

    orig_to_lance = tables.segments.to_lance

    class _FakeDS:
        def __init__(self, result: list[object]) -> None:
            self._result = result
            self.scanner = orig_to_lance().scanner

        def take_blobs(self, _col: str, *, ids: list[int]) -> list[object]:
            return self._result

    monkeypatch.setattr(tables.segments, "to_lance", lambda: _FakeDS([None]))
    with pytest.raises(KeyError, match="has no 'clip_bytes' blob"):
        read_segment_blob(tables, row.segment_id, "clip_bytes")

    monkeypatch.setattr(tables.segments, "to_lance", lambda: _FakeDS([]))
    with pytest.raises(KeyError, match="has no 'clip_bytes' blob"):
        read_segment_blob(tables, row.segment_id, "clip_bytes")

    monkeypatch.setattr(tables.segments, "to_lance", orig_to_lance)


def test_assert_or_set_matching_models_skips_rewrite(tmp_path: Path) -> None:
    tables = ensure_tables(connect(tmp_path / "db"))
    set_embedding_models(tables, text_embed_model="text-a", vision_embed_model="vis-a")
    v_before = tables.metadata.version
    assert_or_set_embedding_models(tables, text_embed_model="text-a", vision_embed_model="vis-a")
    assert tables.metadata.version == v_before


def test_remote_uri_helpers() -> None:
    from lance_video.store import is_remote_uri, normalize_db_path

    uri = "s3://my-bucket/lance-video.db"
    assert is_remote_uri(uri) is True
    assert is_remote_uri("gs://bucket/db") is True
    assert is_remote_uri("./local.db") is False
    assert normalize_db_path(uri) == uri
    assert isinstance(normalize_db_path(uri), str)
    local = normalize_db_path("./local.db")
    assert isinstance(local, Path)
    assert local == Path("./local.db")


def test_open_store_sees_writes_from_another_connection(tmp_path: Path) -> None:
    """A running UI must pick up videos ingested by a separate CLI process."""
    reader = ensure_tables(connect(tmp_path / "db"))
    assert reader.segments.count_rows() == 0
    writer = ensure_tables(connect(tmp_path / "db"))
    vid = "dddd0000dddd0000"
    upsert_segments(writer, [_make_segment_row(vid, 0, np.random.default_rng(9))])
    assert count_segments_for_video(reader, vid) == 1
    assert len(read_video_keyframes(reader, vid)) == 1


def test_delete_video_removes_only_its_extra_frames(tmp_path: Path) -> None:
    tables = ensure_tables(connect(tmp_path / "db"))
    rng = np.random.default_rng(4)
    for vid in ("aaaa", "bbbb"):
        upsert_frames(tables, [_make_frame_row(vid, 0, t, rng) for t in (0.5, 1.5)])
    delete_video(tables, "aaaa")
    assert tables.frames.count_rows() == 2
    assert stored_frames_per_segment(tables, "aaaa") == 1
    assert stored_frames_per_segment(tables, "bbbb") == 3


def _make_frame_row(video_id: str, idx: int, t_s: float, rng: np.random.Generator) -> FrameRow:
    return FrameRow(
        segment_id=segment_id_for(video_id, idx),
        video_id=video_id,
        idx=idx,
        start_s=float(idx * 2),
        end_s=float((idx + 1) * 2),
        keyframe_t_s=t_s,
        text="",
        frames_per_segment=3,
        visual_embedding=_random_vec(VISION_EMBED_DIM, rng),
        keyframe_jpeg=b"jpeg",
    )
