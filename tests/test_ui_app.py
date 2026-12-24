from __future__ import annotations

import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import gradio as gr
import pytest
from PIL import Image

from lance_video import store, ui_app, vlm_server
from lance_video.config import Config, FrameSamplingConfig, SegmentationConfig
from lance_video.pipeline import process_video
from lance_video.search import SearchHit
from lance_video.ui_app import (
    DISCOVER_COLUMNS,
    SEARCH_RESULT_COLUMNS,
    SEGMENTS_COLUMNS,
    VIDEOS_COLUMNS,
    AppContext,
    IngestProgress,
    SegmentMedia,
    _result_row,
    build_app,
    build_context,
    db_stats_markdown,
    delete_video_action,
    discover_for_table,
    keyframe_gallery,
    list_segments_for_video,
    list_videos,
    play_clip,
    rebuild_indexes_action,
    run_ingest_streaming,
    run_search,
    segment_details,
    segment_media,
)
from tests._fakes import FakeVLM, fake_text_embedder, fake_transcriber, fake_vision_embedder


@pytest.fixture
def ctx(tmp_path: Path, fixture_video: Path) -> AppContext:
    """Spin up a real LanceDB-backed context with 5 segments and fake
    encoders. We bypass `build_context()` (which would download real models)
    by constructing `AppContext` directly with the test fakes."""
    cfg = Config(
        segmentation=SegmentationConfig(
            strategy="fixed", segment_seconds=2.0, merge_short_tail=False
        ),
        frames=FrameSamplingConfig(max_long_edge=128, jpeg_quality=60),
        db_path=tmp_path / "db",
    )
    db = store.connect(cfg.db_path)
    tables = store.ensure_tables(db)
    store.set_embedding_models(tables, text_embed_model="fake-e5", vision_embed_model="fake-siglip")
    process_video(
        fixture_video,
        fixture_video.parent,
        cfg,
        tables,
        transcriber=fake_transcriber(),
        text_embedder=fake_text_embedder(),
        vision_embedder=fake_vision_embedder(),
    )
    return AppContext(
        db_path=cfg.db_path,
        tables=tables,
        text_embedder=fake_text_embedder(),
        vision_embedder=fake_vision_embedder(),
    )


def _hit(segment_id: str) -> SearchHit:
    return SearchHit(
        segment_id=segment_id,
        video_id=segment_id.partition(":")[0],
        source_path="/a.mp4",
        relative_path="a.mp4",
        idx=0,
        start_s=0.0,
        end_s=2.0,
        text="hi",
        score=0.5,
    )


# -- run_search --------------------------------------------------------------


def test_run_search_text(ctx: AppContext) -> None:
    # Build FTS first so the hybrid path runs both legs.
    from lance_video.search import ensure_indexes

    ensure_indexes(ctx.tables)

    rows, raw = run_search(ctx, "red.", "text", None, 5, "", 0.4)
    assert len(rows) <= 5
    assert len(raw) == len(rows)
    for rank, row in enumerate(rows, start=1):
        # Row shape matches the table columns: [#, score, title, time, text, video].
        assert len(row) == len(SEARCH_RESULT_COLUMNS)
        assert row[0] == rank
        assert isinstance(row[1], float)
        assert row[5]  # video name is non-empty
        assert row[3].count(":") == 4  # HH:MM:SS–HH:MM:SS time range
    assert all(h.segment_id and h.source_path for h in raw)


def test_run_search_visual_text_query(ctx: AppContext) -> None:
    rows, raw = run_search(ctx, "anything", "visual", None, 3, "", 0.4)
    assert len(rows) == 3
    assert len(raw) == 3


def test_run_search_visual_with_image(ctx: AppContext) -> None:
    img = Image.new("RGB", (32, 32), (255, 0, 0))
    rows, raw = run_search(ctx, "", "visual", img, 3, "", 0.4)
    assert len(rows) == 3
    assert len(raw) == 3


def test_run_search_multi_blends(ctx: AppContext) -> None:
    rows, raw = run_search(ctx, "anything", "multi", None, 4, "", 0.4)
    assert len(rows) == 4
    for h in raw:
        # Multi mode tags both sources in the components dict.
        comps = h.components
        assert "text" in comps or "visual" in comps


def test_run_search_unknown_mode_rejected(ctx: AppContext) -> None:
    with pytest.raises(ValueError, match="unknown mode"):
        run_search(ctx, "x", "bogus", None, 5, "", 0.4)


def test_run_search_text_requires_query(ctx: AppContext) -> None:
    with pytest.raises(ValueError, match="text mode requires"):
        run_search(ctx, "", "text", None, 5, "", 0.4)


def test_run_search_visual_requires_query_or_image(ctx: AppContext) -> None:
    with pytest.raises(ValueError, match="visual mode requires"):
        run_search(ctx, "", "visual", None, 5, "", 0.4)


def test_run_search_multi_requires_query(ctx: AppContext) -> None:
    with pytest.raises(ValueError, match="multi mode requires"):
        run_search(ctx, "", "multi", None, 5, "", 0.4)


def test_run_search_sql_filter_passes_through(ctx: AppContext) -> None:
    _rows, raw = run_search(ctx, "x", "visual", None, 10, "idx >= 3", 0.4)
    # Filter restricts to segments idx 3 and 4 → 2 rows total.
    assert len(raw) <= 2
    for h in raw:
        assert h.idx >= 3


# -- play_clip ---------------------------------------------------------------


def test_play_clip_returns_valid_mp4_path(ctx: AppContext) -> None:
    _, raw = run_search(ctx, "x", "visual", None, 3, "", 0.4)
    assert raw, "fixture should have produced hits"
    path = play_clip(ctx, raw, 0)
    assert path is not None
    p = Path(path)
    assert p.exists()
    assert p.suffix == ".mp4"
    data = p.read_bytes()
    assert b"ftyp" in data[:64]  # valid MP4 container marker


def test_play_clip_out_of_range_returns_none(ctx: AppContext) -> None:
    _, raw = run_search(ctx, "x", "visual", None, 3, "", 0.4)
    assert play_clip(ctx, raw, -1) is None
    assert play_clip(ctx, raw, 999) is None


def test_play_clip_no_selection_returns_none(ctx: AppContext) -> None:
    _, raw = run_search(ctx, "x", "visual", None, 3, "", 0.4)
    assert play_clip(ctx, raw, None) is None
    assert play_clip(ctx, [], 0) is None


# -- helpers -----------------------------------------------------------------


def test_result_row_format() -> None:
    hit = SearchHit(
        segment_id="x:000000",
        video_id="x",
        source_path="/a.mp4",
        relative_path="my/video.mp4",
        idx=0,
        start_s=754.5,
        end_s=784.5,
        text="hello world",
        score=0.83,
        title="A greeting",
    )
    row = _result_row(1, hit)
    assert row == [1, 0.83, "A greeting", hit.time_range(), "hello world", "video"]
    assert "00:12:34" in row[3]  # time_range formatting


def test_segment_details() -> None:
    assert segment_details("Intro", "Says hi.", "0–5") == "**Intro** · 0–5\n\nSays hi."
    assert segment_details("", "", "0–5") == "0–5"


# -- build_context behavior --------------------------------------------------


def test_build_context_cold_starts_on_missing_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A nonexistent DB path is created as an empty store rather than raising,
    so the UI can launch cold and ingest from the Ingest tab. Search over the
    empty store returns no results."""
    import lance_video.ui_app as ui_app

    monkeypatch.setattr(ui_app, "get_text_embedder", lambda *a, **k: fake_text_embedder())
    monkeypatch.setattr(ui_app, "get_vision_embedder", lambda *a, **k: fake_vision_embedder())

    db_path = tmp_path / "no-such-db"
    ctx = build_context(db_path)

    assert db_path.exists()
    assert ctx.tables.segments.count_rows() == 0
    assert ctx.tables.videos.count_rows() == 0

    rows, raw = run_search(ctx, "anything", "text", None, 5, "", 0.4)
    assert rows == []
    assert raw == []


# -- Gradio build is importable but lazy ------------------------------------


def test_build_app_runs(ctx: AppContext) -> None:
    """`build_app` should import gradio + return a Blocks without crashing.
    We don't launch a server, just verify construction."""
    from lance_video.ui_app import build_app

    demo = build_app(ctx)
    # Gradio Blocks expose `.fns` (a registry of event handlers) and `.title`.
    assert demo is not None
    assert hasattr(demo, "launch")
    # Must have wired the Search / Ingest / Database tabs — at minimum the
    # search-button click, gallery-select, discover, run-ingest, refresh,
    # video-row-select, delete, and reindex handlers.
    n_handlers = len(getattr(demo, "fns", []) or [])
    assert n_handlers >= 8, f"expected at least 8 event handlers, got {n_handlers}"


# ===========================================================================
# Database view
# ===========================================================================


def test_list_videos_shape_and_segment_count(ctx: AppContext) -> None:
    rows = list_videos(ctx.tables)
    assert len(rows) == 1
    row = rows[0]
    for col in VIDEOS_COLUMNS:
        assert hasattr(row, col), f"missing column {col}"
    # The fixture video is 10 s segmented at 2 s with no tail merge → 5 segments.
    assert row.segments == 5
    assert row.duration_s == pytest.approx(10.0, abs=0.1)
    assert row.width == 320 and row.height == 240
    assert row.size_mb > 0


def test_list_segments_for_video(ctx: AppContext) -> None:
    vids = list_videos(ctx.tables)
    rows = list_segments_for_video(ctx.tables, vids[0].video_id)
    assert len(rows) == 5
    for r in rows:
        for col in SEGMENTS_COLUMNS:
            assert hasattr(r, col)
    # Ordered by idx ascending.
    assert [r.idx for r in rows] == [0, 1, 2, 3, 4]
    assert [r.time for r in rows][:2] == ["00:00:00–00:00:02", "00:00:02–00:00:04"]
    assert {r.length_s for r in rows} == {2}
    assert {(r.title, r.summary) for r in rows} == {("", "")}
    assert vids[0].segmented_by == "fixed, 2 s"


def test_semantic_segments_show_titles_and_summaries(
    fresh_ctx: AppContext, tmp_path: Path, fixture_video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("lance_video.stages.LocalVLM", lambda *_: FakeVLM([0, 1]))
    list(run_ingest_streaming(fresh_ctx, fixture_video))
    [video] = list_videos(fresh_ctx.tables)
    assert video.segmented_by == "semantic"
    segments = list_segments_for_video(fresh_ctx.tables, video.video_id)
    assert segments[0].title == "T0" and segments[0].summary == "S0"

    rows, hits = run_search(fresh_ctx, "anything", "text", None, 5, "", 0.4)
    assert {(h.title, h.summary) for h in hits} == {(s.title, s.summary) for s in segments}
    assert rows[0][SEARCH_RESULT_COLUMNS.index("title")] == hits[0].title


def test_list_segments_for_unknown_video_id(ctx: AppContext) -> None:
    assert list_segments_for_video(ctx.tables, "no-such-id") == []


def test_keyframe_gallery_lists_frames_in_order(ctx: AppContext) -> None:
    vid = list_videos(ctx.tables)[0].video_id
    frames = keyframe_gallery(ctx.tables, vid)
    assert [f.segment_id for f in frames] == [store.segment_id_for(vid, i) for i in range(5)]
    assert frames[1].caption == "#1 · 00:00:03"
    for f in frames:
        assert Path(f.path).read_bytes() == store.read_segment_blob(
            ctx.tables, f.segment_id, "keyframe_jpeg"
        )
    # Re-opening the same video reuses the same files.
    assert keyframe_gallery(ctx.tables, vid) == frames


def test_keyframe_gallery_unknown_video(ctx: AppContext) -> None:
    assert keyframe_gallery(ctx.tables, "no-such-id") == []


def test_segment_media_returns_clip_and_keyframe(ctx: AppContext) -> None:
    vid = list_videos(ctx.tables)[0].video_id
    media = segment_media(ctx.tables, store.segment_id_for(vid, 2))
    assert media.clip_path is not None and media.keyframe_path is not None
    assert b"ftyp" in Path(media.clip_path).read_bytes()[:64]
    with Image.open(media.keyframe_path) as img:
        assert img.format == "JPEG"
    assert segment_media(ctx.tables, "gone:000000") == SegmentMedia(None, None)


def _handler(demo: Any, name: str) -> Any:
    return next(fn.fn for fn in demo.fns.values() if fn.name == name)


def _select(index: Any, row_value: list[Any] | None = None) -> gr.SelectData:
    return gr.SelectData(None, {"index": index, "value": None, "row_value": row_value})


def test_ingest_progress_is_a_percentage(
    ctx: AppContext, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    updates = [ui_app.IngestProgress(0.5625, "working"), ui_app.IngestProgress(1.0, "done")]
    monkeypatch.setattr(ui_app, "run_ingest_streaming", lambda *a, **k: iter(updates))
    on_ingest = _handler(build_app(ctx), "_on_ingest")
    options = ("semantic", True, "", "", 30, 0, True, 5, 0, 0.5, 1, 85, 512, False)
    assert list(on_ingest(str(tmp_path), "", "", *options)) == [(56, "working"), (100, "done")]


def test_only_the_selected_segmentation_options_show(ctx: AppContext) -> None:
    demo = build_app(ctx)
    labels = {b.label: b for b in demo.blocks.values() if getattr(b, "label", None)}
    semantic, fixed = labels["describe_pictures"], labels["segment_seconds"]

    def shown(block: Any) -> bool:
        while block is not None:
            if block.visible is False:
                return False
            block = block.parent
        return True

    assert labels["segment_by"].value == "semantic"
    assert shown(semantic) and not shown(fixed)

    on_change = _handler(demo, "_on_segment_by")
    assert [u["visible"] for u in on_change("fixed")] == [False, True]
    assert [u["visible"] for u in on_change("semantic")] == [True, False]


def test_database_drilldown_handlers(ctx: AppContext) -> None:
    demo = build_app(ctx)
    vid = list_videos(ctx.tables)[0].video_id

    selected, segs, frames, frame_ids, clip, frame, details = _handler(demo, "_on_video_select")(
        [[vid]], _select([0, 0])
    )
    assert selected == vid
    assert len(segs) == len(frames["value"]) == len(frame_ids) == 5
    assert frames["selected_index"] is None  # drop the previous video's highlight
    assert clip["value"] is None and frame["value"] is None and details == ""

    on_frame = _handler(demo, "_on_frame_select")
    clip, frame, details = on_frame(frame_ids, _select(3))
    assert clip["value"].endswith(".mp4") and frame["value"].endswith(".jpg")
    assert clip["label"] == "Clip · segment #3"
    assert details == "00:00:06–00:00:08"
    assert "value" not in on_frame(frame_ids, _select(99))[0]

    # Sorted table: the clicked row's `idx` cell wins over its display position.
    on_segment = _handler(demo, "_on_segment_select")
    clip, _, _ = on_segment(vid, _select([0, 3], [4, 8.0, 10.0, "text"]))
    assert clip["label"] == "Clip · segment #4"
    assert "value" not in on_segment("", _select([0, 0], [4, 8.0, 10.0, "text"]))[0]

    cleared = _handler(demo, "_on_video_select")([[vid]], _select([7, 0]))
    assert cleared[:2] == ("", []) and cleared[2]["value"] == [] and cleared[3] == []


def test_mind_map_tab(
    fresh_ctx: AppContext, fixture_video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeVLM([0, 1])
    monkeypatch.setattr("lance_video.stages.LocalVLM", lambda *_: fake)
    monkeypatch.setattr("lance_video.ui_app.LocalVLM", lambda *_: fake)
    list(run_ingest_streaming(fresh_ctx, fixture_video))
    [video] = list_videos(fresh_ctx.tables)
    demo = build_app(fresh_ctx)

    dropdown, drawing, summary, clip, details = _handler(demo, "_on_map_tab")(None)
    assert dropdown["value"] == video.video_id  # the first video is shown right away
    assert 'data-kind="part" data-number="0"' in drawing and "Everything" in drawing
    assert summary == "A video." and clip["value"] is None and details == ""

    def pick(kind: str, number: object) -> tuple[Any, Any]:
        event = SimpleNamespace(kind=kind, number=number)
        return _handler(demo, "_on_map_pick")(video.video_id, event)

    clip, details = pick("part", 0)
    assert clip["value"].endswith(".mp4") and "**T0**" in details and "S0" in details
    clip, details = pick("theme", 0)
    assert "value" not in clip and "All of it." in details
    for kind, number in [("theme", 9), ("part", -1), ("part", "0"), ("other", 0)]:
        assert all("value" not in update for update in pick(kind, number))

    fresh_ctx.tables.mind_maps.delete("true")
    assert "No mind map yet" in _handler(demo, "_show_map")(video.video_id)[1]
    assert _handler(demo, "_on_build_map")(video.video_id, "", "")[1] == "A video."


def test_mind_map_needs_titled_segments(ctx: AppContext) -> None:
    demo = build_app(ctx)
    vid = list_videos(ctx.tables)[0].video_id
    assert "No mind map yet" in _handler(demo, "_show_map")(vid)[1]
    with pytest.raises(gr.Error, match="semantic segmentation"):
        _handler(demo, "_on_build_map")(vid, "", "")
    with pytest.raises(gr.Error, match="Choose a video"):
        _handler(demo, "_on_build_map")(None, "", "")


def test_database_delete_clears_drilldown_only_on_success(ctx: AppContext) -> None:
    demo = build_app(ctx)
    vid = list_videos(ctx.tables)[0].video_id
    on_delete = _handler(demo, "_on_delete_video")
    n_outputs = next(len(f.outputs) for f in demo.fns.values() if f.name == "_on_delete_video")

    refused = on_delete(vid, False)
    assert len(refused) == n_outputs
    assert all("value" not in update for update in refused[4:])

    deleted = on_delete(vid, True)
    assert len(deleted) == n_outputs
    assert deleted[0].startswith("deleted ")
    assert deleted[1] is False
    assert deleted[3:6] == ([], "", [])
    assert deleted[6]["value"] == [] and deleted[7] == []
    assert deleted[8]["value"] is None and deleted[9]["value"] is None


def test_list_videos_and_segments_round_float32_noise(fresh_ctx: AppContext) -> None:
    from datetime import UTC, datetime

    import numpy as np

    store.upsert_video(
        fresh_ctx.tables,
        store.VideoRow(
            video_id="f32vid",
            source_path="/v.mp4",
            relative_path="v.mp4",
            duration_s=30.4,
            fps=29.97,
            width=640,
            height=360,
            codec="h264",
            size_bytes=1024,
            ingested_at=datetime.now(UTC),
            segment_seconds=30.4,
            overlap_seconds=0.0,
            transcript_full="hello",
        ),
    )
    store.upsert_segments(
        fresh_ctx.tables,
        [
            store.SegmentRow(
                segment_id="f32vid:000000",
                video_id="f32vid",
                idx=0,
                start_s=0.1,
                end_s=30.4,
                keyframe_t_s=15.2,
                text="hello",
                text_embedding=np.zeros(1024, dtype=np.float32).tolist(),
                visual_embedding=np.zeros(1152, dtype=np.float32).tolist(),
                clip_bytes=b"clip",
                keyframe_jpeg=b"jpg",
            )
        ],
    )
    vrows = list_videos(fresh_ctx.tables)
    assert vrows[0].duration_s == 30.4
    assert vrows[0].fps == 29.97
    assert vrows[0].segmented_by == "fixed, 30.4 s"
    srows = list_segments_for_video(fresh_ctx.tables, "f32vid")
    assert srows[0].time == "00:00:00–00:00:30"
    assert srows[0].length_s == 30


def test_schema_markdown_explains_every_column(ctx: AppContext) -> None:
    md = ui_app.schema_markdown(ctx.tables)
    for name in (
        "videos",
        "segments",
        "frames",
        "timelines",
        "mind_maps",
        "scene_cards",
        "_metadata",
    ):
        assert f"#### `{name}`" in md
    assert "|  |" not in md  # a column without a note
    assert "| `text_embedding` | vector of 1024 |" in md
    assert "| `clip_bytes` | blob |" in md
    assert "| `shots` | list of {t_s, score} |" in md


def test_db_stats_name_the_local_model(ctx: AppContext, monkeypatch: pytest.MonkeyPatch) -> None:
    assert "no Qwen 4 GGUF found" in db_stats_markdown(ctx.tables)
    monkeypatch.setattr(vlm_server, "find_model", lambda: Path("Qwen4-Q4-00001-of-00002.gguf"))
    assert "mind maps: `Qwen4-Q4`" in db_stats_markdown(ctx.tables)

    def missing() -> None:
        raise vlm_server.ServerStartError("LV_VLM_GGUF is set to x, which is not a file")

    monkeypatch.setattr(vlm_server, "find_model", missing)
    assert "not a file" in db_stats_markdown(ctx.tables)


def test_db_stats_markdown_contains_key_facts(ctx: AppContext) -> None:
    md = db_stats_markdown(ctx.tables, ctx.db_path)
    assert "videos:" in md
    assert "segments:" in md
    assert "fake-e5" in md
    assert "fake-siglip" in md


def test_delete_video_action_requires_confirm(ctx: AppContext) -> None:
    vid = list_videos(ctx.tables)[0].video_id
    status = delete_video_action(ctx.tables, vid, confirm=False)
    assert "confirmation required" in status.lower()
    # Row must still be there.
    assert ctx.tables.videos.count_rows() == 1


def test_delete_video_action_with_confirm_removes_row_and_segments(
    ctx: AppContext,
) -> None:
    vid = list_videos(ctx.tables)[0].video_id
    assert ctx.tables.videos.count_rows() == 1
    assert ctx.tables.segments.count_rows() == 5

    status = delete_video_action(ctx.tables, vid, confirm=True)
    assert vid in status

    assert ctx.tables.videos.count_rows() == 0
    assert ctx.tables.segments.count_rows() == 0


def test_delete_video_action_unknown_id(ctx: AppContext) -> None:
    status = delete_video_action(ctx.tables, "no-such-id-123", confirm=True)
    assert "no row" in status.lower()


def test_delete_video_action_empty_id(ctx: AppContext) -> None:
    status = delete_video_action(ctx.tables, "", confirm=True)
    assert "no video selected" in status.lower()


def test_rebuild_indexes_action_runs(ctx: AppContext) -> None:
    status = rebuild_indexes_action(ctx.tables)
    assert "fts_text" in status
    assert "vec_text_embedding" in status
    assert "vec_visual_embed" in status


# ===========================================================================
# Ingest view
# ===========================================================================


def test_discover_for_table_finds_videos(tmp_path: Path, fixture_video: Path) -> None:
    root = tmp_path / "src"
    root.mkdir()
    shutil.copy(fixture_video, root / "a.mp4")
    (root / "sub").mkdir()
    shutil.copy(fixture_video, root / "sub" / "b.mp4")

    rows = discover_for_table(root)
    assert len(rows) == 2
    for r in rows:
        for col in DISCOVER_COLUMNS:
            assert hasattr(r, col)
        assert r.size_mb > 0


def test_discover_for_table_respects_exclude(tmp_path: Path, fixture_video: Path) -> None:
    root = tmp_path / "src"
    root.mkdir()
    shutil.copy(fixture_video, root / "keep.mp4")
    shutil.copy(fixture_video, root / "drop_me.mp4")

    rows = discover_for_table(root, exclude=("*drop*",))
    names = [r.name for r in rows]
    assert "keep.mp4" in names
    assert "drop_me.mp4" not in names


def test_discover_for_table_missing_root(tmp_path: Path) -> None:
    assert discover_for_table(tmp_path / "no-such") == []


def test_discover_for_table_file_argument(tmp_path: Path, fixture_video: Path) -> None:
    """A single file path: `discovery.walk` already handles it; we pass it
    through. Useful for the UI when the textbox points at one file rather
    than a directory."""
    target = tmp_path / "one.mp4"
    shutil.copy(fixture_video, target)
    rows = discover_for_table(target)
    assert len(rows) == 1
    assert rows[0].name == "one.mp4"


# -- ingest streaming --------------------------------------------------------


@pytest.fixture
def fresh_ctx(tmp_path: Path) -> AppContext:
    """Empty DB + fake encoders + a fake-transcriber wired into get_transcriber.

    Unlike `ctx`, this fixture starts with zero rows so the streaming ingest
    populates the DB during the test."""
    db_path = tmp_path / "db"
    db = store.connect(db_path)
    tables = store.ensure_tables(db)
    store.set_embedding_models(tables, text_embed_model="fake-e5", vision_embed_model="fake-siglip")
    ctx = AppContext(
        db_path=db_path,
        tables=tables,
        text_embedder=fake_text_embedder(),
        vision_embedder=fake_vision_embedder(),
        device="cpu",
        whisper_model="fake-whisper",
    )
    # Bypass the real Whisper loader — return our fake transcriber instead.
    ctx.get_transcriber = lambda: fake_transcriber()  # type: ignore[method-assign]
    return ctx


def test_run_ingest_streaming_processes_each_video(
    fresh_ctx: AppContext, tmp_path: Path, fixture_video: Path
) -> None:
    root = tmp_path / "ingest"
    root.mkdir()
    shutil.copy(fixture_video, root / "a.mp4")
    shutil.copy(fixture_video, root / "b.mp4")

    progress_values: list[float] = []
    last_log = ""
    for update in run_ingest_streaming(
        fresh_ctx,
        root,
        segment_by="fixed",
        segment_seconds=2.0,
        merge_short_tail=False,
        frame_max_long_edge=128,
        frame_jpeg_quality=60,
    ):
        progress_values.append(update.fraction)
        last_log = update.log

    # Final progress is 1.0, and there's a yield per video plus the bookend pair.
    assert progress_values[-1] == 1.0
    assert progress_values[0] == 0.0
    # Two videos written.
    assert fresh_ctx.tables.videos.count_rows() == 2
    assert fresh_ctx.tables.segments.count_rows() == 10
    assert "succeeded=2" in last_log
    # FTS index built automatically — final log line includes the status.
    assert "indexes:" in last_log
    assert "fts_text=" in last_log


def test_run_ingest_streaming_no_match(fresh_ctx: AppContext, tmp_path: Path) -> None:
    empty = tmp_path / "nothing"
    empty.mkdir()
    yields = list(run_ingest_streaming(fresh_ctx, empty, segment_by="fixed", segment_seconds=2.0))
    assert yields
    final_prog, final_log = yields[-1].fraction, yields[-1].log
    assert final_prog == 1.0
    assert "no videos matched" in final_log


def test_run_ingest_streaming_missing_root(fresh_ctx: AppContext, tmp_path: Path) -> None:
    yields = list(
        run_ingest_streaming(
            fresh_ctx, tmp_path / "absent", segment_by="fixed", segment_seconds=2.0
        )
    )
    final_prog, final_log = yields[-1].fraction, yields[-1].log
    assert final_prog == 1.0
    assert "does not exist" in final_log


def test_run_ingest_streaming_skip_on_re_run(
    fresh_ctx: AppContext, tmp_path: Path, fixture_video: Path
) -> None:
    root = tmp_path / "ingest"
    root.mkdir()
    shutil.copy(fixture_video, root / "a.mp4")

    # First run writes the row.
    for _ in run_ingest_streaming(
        fresh_ctx, root, segment_by="fixed", segment_seconds=2.0, merge_short_tail=False
    ):
        pass
    assert fresh_ctx.tables.segments.count_rows() == 5

    # Second run with same config skips.
    last_log = ""
    for update in run_ingest_streaming(
        fresh_ctx, root, segment_by="fixed", segment_seconds=2.0, merge_short_tail=False
    ):
        last_log = update.log
    assert "skip" in last_log.lower()
    assert "skipped=1" in last_log


def test_run_ingest_streaming_force_reingests(
    fresh_ctx: AppContext, tmp_path: Path, fixture_video: Path
) -> None:
    root = tmp_path / "ingest"
    root.mkdir()
    shutil.copy(fixture_video, root / "a.mp4")

    for _ in run_ingest_streaming(
        fresh_ctx, root, segment_by="fixed", segment_seconds=2.0, merge_short_tail=False
    ):
        pass
    last_log = ""
    for update in run_ingest_streaming(
        fresh_ctx, root, segment_by="fixed", segment_seconds=2.0, merge_short_tail=False, force=True
    ):
        last_log = update.log
    assert "succeeded=1" in last_log


# -- AppContext.get_transcriber ----------------------------------------------


def test_app_context_carries_device_and_whisper_model() -> None:
    """The default field values shouldn't require touching the real Whisper
    loader unless `.get_transcriber()` is actually called."""
    db_path = Path("/tmp/does-not-exist-for-this-assertion")
    fake_tables = object()  # type: ignore[assignment]
    ctx = AppContext(
        db_path=db_path,
        tables=fake_tables,  # type: ignore[arg-type]
        text_embedder=fake_text_embedder(),
        vision_embedder=fake_vision_embedder(),
        device="cuda",
        whisper_model="medium.en",
    )
    assert ctx.device == "cuda"
    assert ctx.whisper_model == "medium.en"


def test_app_context_get_transcriber_delegates(monkeypatch: pytest.MonkeyPatch) -> None:
    import lance_video.ui_app as ui_app

    seen: list[tuple[str, str]] = []

    def _fake_get(model_name: str, *, device: str = "auto") -> object:
        seen.append((model_name, device))
        return fake_transcriber()

    monkeypatch.setattr(ui_app, "get_transcriber", _fake_get)
    ctx = AppContext(
        db_path=Path("/tmp/unused"),
        tables=object(),  # type: ignore[arg-type]
        text_embedder=fake_text_embedder(),
        vision_embedder=fake_vision_embedder(),
        device="cpu",
        whisper_model="tiny.en",
    )
    ctx.get_transcriber()
    assert seen == [("tiny.en", "cpu")]


def test_result_row_truncates_long_text() -> None:
    hit = SearchHit(
        segment_id="x:000000",
        video_id="x",
        source_path="/a.mp4",
        relative_path="a.mp4",
        idx=0,
        start_s=0.0,
        end_s=2.0,
        text="w" * 120,
        score=0.5,
    )
    row = _result_row(1, hit)
    assert row[4] == ("w" * 87) + "..."


def test_play_clip_missing_blob_returns_none(
    ctx: AppContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _missing(*_a: object, **_kw: object) -> bytes:
        raise KeyError("gone")

    monkeypatch.setattr(store, "read_segment_blob", _missing)
    assert play_clip(ctx, [_hit("v:000000")], 0) is None


def test_list_videos_empty_and_sorted(
    fresh_ctx: AppContext, tmp_path: Path, fixture_video: Path
) -> None:
    assert list_videos(fresh_ctx.tables) == []

    root = tmp_path / "sorted"
    root.mkdir()
    shutil.copy(fixture_video, root / "z.mp4")
    shutil.copy(fixture_video, root / "a.mp4")
    for _ in run_ingest_streaming(
        fresh_ctx, root, segment_by="fixed", segment_seconds=2.0, merge_short_tail=False
    ):
        pass
    rows = list_videos(fresh_ctx.tables)
    assert [r.relative_path for r in rows] == ["a.mp4", "z.mp4"]


def test_discover_for_table_edge_cases(
    tmp_path: Path, fixture_video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Note: pathlib collapses Path("") to Path(".") before the call, so callers
    # guard empty strings directly; Path("   ") covers the blank-strip path.
    assert discover_for_table(Path("   ")) == []

    one = tmp_path / "one.mp4"
    shutil.copy(fixture_video, one)
    single_rows = discover_for_table(one)
    assert len(single_rows) == 1
    assert single_rows[0].relative_path == "one.mp4"

    orig_stat = Path.stat

    def _boom_stat(self: Path, *a: object, **kw: object):
        if self.name == "one.mp4":
            raise OSError("no access")
        return orig_stat(self, *a, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "stat", _boom_stat)
    rows = discover_for_table(one)
    assert rows[0].size_mb == 0.0


def test_run_ingest_streaming_blank_and_invalid_config(
    fresh_ctx: AppContext, tmp_path: Path
) -> None:
    assert list(run_ingest_streaming(fresh_ctx, Path("   "))) == [
        IngestProgress(1.0, "no path provided")
    ]

    root = tmp_path / "vids"
    root.mkdir()
    last = list(
        run_ingest_streaming(
            fresh_ctx, root, segment_by="fixed", segment_seconds=5.0, overlap_seconds=5.0
        )
    )[-1]
    assert last.fraction == 1.0
    assert "invalid config:" in last.log


def test_run_ingest_streaming_globs_mismatch_and_failure(
    fresh_ctx: AppContext, tmp_path: Path, fixture_video: Path
) -> None:
    root = tmp_path / "glob_root"
    root.mkdir()
    shutil.copy(fixture_video, root / "keep.mp4")
    shutil.copy(fixture_video, root / "skip_me.mp4")
    (root / "bad.mp4").write_bytes(b"not a video")

    last_log = ""
    for update in run_ingest_streaming(
        fresh_ctx,
        root,
        segment_by="fixed",
        segment_seconds=2.0,
        merge_short_tail=False,
        include=("*.mp4",),
        exclude=("*skip*",),
    ):
        last_log = update.log
    assert "succeeded=1" in last_log
    assert "failed=1" in last_log
    assert "FAILED" in last_log

    # Different embedder model on populated store aborts before transcribing.
    fresh_ctx.text_embedder.model_name = "other-e5"
    last = list(run_ingest_streaming(fresh_ctx, root, segment_by="fixed", segment_seconds=2.0))[-1]
    assert last.fraction == 1.0
    assert "ingest aborted:" in last.log


def test_build_app_empty_db(fresh_ctx: AppContext) -> None:
    from lance_video.ui_app import build_app

    demo = build_app(fresh_ctx)
    assert demo is not None


def test_launch_wires_context_app_and_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import lance_video.ui_app as ui_app

    calls: dict[str, object] = {}

    class _FakeDemo:
        def launch(self, **kwargs: object) -> None:
            calls["launch"] = kwargs

    def _fake_ctx(db_path: Path, *, device: str = "auto") -> object:
        calls["ctx"] = (db_path, device)
        return object()

    def _fake_app(ctx: object) -> _FakeDemo:
        calls["app"] = ctx is not None
        return _FakeDemo()

    monkeypatch.setattr(ui_app, "build_context", _fake_ctx)
    monkeypatch.setattr(ui_app, "build_app", _fake_app)

    db_path = tmp_path / "db"
    ui_app.launch(db_path, host="0.0.0.0", port=7861, device="cpu", share=True)
    assert calls["ctx"] == (db_path, "cpu")
    assert calls["app"] is True
    launch_kw = calls["launch"]
    assert isinstance(launch_kw, dict)
    assert launch_kw["server_name"] == "0.0.0.0"
    assert launch_kw["server_port"] == 7861
    assert launch_kw["share"] is True
    assert launch_kw["css"] == ui_app.APP_CSS
    import gradio as gr

    theme = launch_kw["theme"]
    assert isinstance(theme, gr.themes.Base)
    assert theme.block_title_background_fill == "none"
    assert theme.body_background_fill_dark == "#1b1b1d"


def test_guide_markdown_and_tab_present(ctx: AppContext) -> None:
    import gradio as gr

    from lance_video.ui_app import build_app, guide_markdown

    md = guide_markdown()
    for heading in ("### Search", "### Ingest", "### Database", "### Guide"):
        assert heading in md
    for control in ("min_tail_seconds", "Visual weight", "Rebuild indexes", "Danger zone"):
        assert control in md

    demo = build_app(ctx)
    tab_labels = [
        getattr(block, "label", None) for block in demo.blocks.values() if isinstance(block, gr.Tab)
    ]
    assert tab_labels == ["Ingest", "Search", "Mind map", "Database", "Guide"]

    ingest_inputs = [
        block
        for block in demo.blocks.values()
        if isinstance(block, gr.Textbox) and getattr(block, "label", None) == "Videos directory"
    ]
    assert len(ingest_inputs) == 1
    assert ingest_inputs[0].value == "./videos"


def test_selected_video_id_from_table_formats() -> None:
    import pandas as pd

    from lance_video.ui_app import selected_video_id_from_table

    df = pd.DataFrame([{"video_id": "v1", "relative_path": "a.mp4"}, {"video_id": "v2"}])
    assert selected_video_id_from_table(df, 0) == "v1"
    assert selected_video_id_from_table(df, 1) == "v2"
    assert selected_video_id_from_table(df, 2) is None
    assert selected_video_id_from_table(df, -1) is None

    df_no_col = pd.DataFrame([["v9", "b.mp4"]])
    assert selected_video_id_from_table(df_no_col, 0) == "v9"

    assert selected_video_id_from_table([["v3", "x.mp4"]], 0) == "v3"
    assert selected_video_id_from_table([{"video_id": "v4"}], 0) == "v4"
    assert selected_video_id_from_table({"data": [["v5", "y.mp4"]]}, 0) == "v5"
    assert selected_video_id_from_table({"data": []}, 0) is None
    assert selected_video_id_from_table([[]], 0) is None
    assert selected_video_id_from_table(None, 0) is None


def test_play_clip_empty_blob_returns_none(
    ctx: AppContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(store, "read_segment_blob", lambda *_a, **_kw: b"")
    assert play_clip(ctx, [_hit("v:000000")], 0) is None


def test_run_ingest_streaming_forwards_min_tail_seconds(
    fresh_ctx: AppContext, tmp_path: Path, fixture_video: Path
) -> None:
    root = tmp_path / "tail_root"
    root.mkdir()
    shutil.copy(fixture_video, root / "a.mp4")

    list(
        run_ingest_streaming(
            fresh_ctx,
            root,
            segment_by="fixed",
            segment_seconds=6.0,
            merge_short_tail=True,
            min_tail_seconds=4.5,
        )
    )
    # 10s fixture with 6s segments has a 4s tail (< 4.5s), merged into 1 segment.
    assert fresh_ctx.tables.segments.count_rows() == 1


def test_run_ingest_streaming_emits_verbose_stage_progress(
    fresh_ctx: AppContext, tmp_path: Path, fixture_video: Path
) -> None:
    root = tmp_path / "verbose_root"
    root.mkdir()
    shutil.copy(fixture_video, root / "a.mp4")

    yields = list(
        run_ingest_streaming(
            fresh_ctx,
            root,
            segment_by="fixed",
            segment_seconds=2.0,
            merge_short_tail=False,
            frame_max_long_edge=128,
            frame_jpeg_quality=60,
        )
    )
    progress_values = [u.fraction for u in yields]
    assert any(0.0 < p < 1.0 for p in progress_values)
    final_log = yields[-1].log
    assert "config:" in final_log
    assert "whisper ready" in final_log
    assert "[1/1] a.mp4" in final_log
    for idx, stage in enumerate(
        ("probe", "transcribe", "segment", "clip", "frame", "embed_text", "embed_vision", "write"),
        start=1,
    ):
        assert f"[{idx}/8] {stage} —" in final_log
    assert "indexes:" in final_log
    assert "s)" in final_log


def test_build_context_preserves_remote_uri(monkeypatch: pytest.MonkeyPatch) -> None:
    import lance_video.ui_app as ui_app

    uri = "s3://example-bucket/lance-video.db"
    connected: list[object] = []
    monkeypatch.setattr(
        ui_app.store, "connect", lambda target: connected.append(target) or object()
    )
    monkeypatch.setattr(ui_app.store, "ensure_tables", lambda _db: object())
    monkeypatch.setattr(ui_app.store, "get_embedding_models", lambda _t: (None, None))
    monkeypatch.setattr(ui_app, "get_text_embedder", lambda *a, **k: fake_text_embedder())
    monkeypatch.setattr(ui_app, "get_vision_embedder", lambda *a, **k: fake_vision_embedder())

    built = build_context(uri, device="cpu")
    assert built.db_path == uri
    assert isinstance(built.db_path, str)
    assert connected == [uri]


def test_run_ingest_streaming_cancel_before_and_during_whisper(
    fresh_ctx: AppContext, tmp_path: Path, fixture_video: Path
) -> None:
    import threading

    root = tmp_path / "cancel_early"
    root.mkdir()
    shutil.copy(fixture_video, root / "a.mp4")

    # 1. Pre-set cancel skips get_transcriber() completely.
    called = False

    def _boom_transcriber() -> object:
        nonlocal called
        called = True
        raise AssertionError("should not load whisper")

    fresh_ctx.get_transcriber = _boom_transcriber  # type: ignore[method-assign]
    pre_ev = threading.Event()
    pre_ev.set()
    yields = list(
        run_ingest_streaming(
            fresh_ctx, root, segment_by="fixed", segment_seconds=2.0, cancel_event=pre_ev
        )
    )
    assert not called
    final_prog, final_log = yields[-1].fraction, yields[-1].log
    assert final_prog == 0.0
    assert "cancelled before loading whisper model" in final_log
    assert "cancelled — succeeded=0" in final_log

    # 2. Cancel set while get_transcriber() is running stops before processing any video.
    mid_ev = threading.Event()

    def _cancel_while_loading() -> object:
        mid_ev.set()
        return fake_transcriber()

    fresh_ctx.get_transcriber = _cancel_while_loading  # type: ignore[method-assign]
    yields2 = list(
        run_ingest_streaming(
            fresh_ctx, root, segment_by="fixed", segment_seconds=2.0, cancel_event=mid_ev
        )
    )
    prog2, log2 = yields2[-1].fraction, yields2[-1].log
    assert prog2 == 0.0
    assert "whisper ready" in log2
    assert "[1/1]" not in log2
    assert "cancelled — succeeded=0" in log2
    assert fresh_ctx.tables.videos.count_rows() == 0


def test_run_ingest_streaming_cancel_mid_video_indexes_completed(
    fresh_ctx: AppContext,
    tmp_path: Path,
    fixture_video: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading

    from lance_video import clipper

    root = tmp_path / "cancel_mid"
    root.mkdir()
    shutil.copy(fixture_video, root / "a.mp4")
    shutil.copy(fixture_video, root / "b.mp4")

    ev = threading.Event()
    orig_extract = clipper.extract_clip_bytes

    def _cancel_on_b(path: Path, start_s: float, end_s: float, *, precise: bool = True) -> bytes:
        if path.name == "b.mp4":
            ev.set()
        return orig_extract(path, start_s, end_s, precise=precise)

    monkeypatch.setattr(clipper, "extract_clip_bytes", _cancel_on_b)
    yields = list(
        run_ingest_streaming(
            fresh_ctx,
            root,
            segment_by="fixed",
            segment_seconds=2.0,
            merge_short_tail=False,
            frame_max_long_edge=128,
            frame_jpeg_quality=60,
            cancel_event=ev,
        )
    )
    final_prog, final_log = yields[-1].fraction, yields[-1].log
    assert 0.0 < final_prog < 1.0
    assert fresh_ctx.tables.videos.count_rows() == 1
    assert "— cancelled" in final_log
    assert "cancelled  b.mp4" in final_log
    assert "indexes:" in final_log
    assert "cancelled — succeeded=1" in final_log


def test_run_ingest_streaming_cancel_during_write_completes_video(
    fresh_ctx: AppContext,
    tmp_path: Path,
    fixture_video: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading

    from lance_video import stages as stages_mod

    root = tmp_path / "cancel_write"
    root.mkdir()
    shutil.copy(fixture_video, root / "a.mp4")
    shutil.copy(fixture_video, root / "b.mp4")

    ev = threading.Event()
    orig_upsert_video = stages_mod.upsert_video

    def _cancel_on_write(tables: store.StoreTables, row: store.VideoRow) -> None:
        ev.set()
        orig_upsert_video(tables, row)

    monkeypatch.setattr(stages_mod, "upsert_video", _cancel_on_write)
    yields = list(
        run_ingest_streaming(
            fresh_ctx,
            root,
            segment_by="fixed",
            segment_seconds=2.0,
            merge_short_tail=False,
            frame_max_long_edge=128,
            frame_jpeg_quality=60,
            cancel_event=ev,
        )
    )
    final_prog, final_log = yields[-1].fraction, yields[-1].log
    assert 0.0 < final_prog < 1.0
    assert fresh_ctx.tables.videos.count_rows() == 1
    assert "[2/2]" not in final_log
    assert "cancelled — succeeded=1" in final_log


def test_build_app_cancel_uses_cooperative_handler(ctx: AppContext) -> None:
    from lance_video.ui_app import build_app

    demo = build_app(ctx)
    fns = list(demo.fns.values())
    assert all(not fn.cancels for fn in fns), "expected no Gradio abrupt cancels=[] wiring"
    assert any(fn.concurrency_limit is None for fn in fns), (
        "expected Cancel handler to run without concurrency blocking"
    )
