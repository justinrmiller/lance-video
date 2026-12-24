from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from lance_video import search, store
from lance_video.config import (
    MAX_FRAMES_PER_SEGMENT,
    Config,
    FrameSamplingConfig,
    SegmentationConfig,
)
from lance_video.embed_text import E5Embedder
from lance_video.models import Transcript, TranscriptWord
from lance_video.shots import ShotChange
from lance_video.stages import (
    DEFAULT_STAGES,
    EmbedTextStage,
    EmbedVisionStage,
    FrameStage,
    PipelineContext,
    ProbeStage,
    SegmentStage,
    TranscribeStage,
    WorkingSegment,
    WriteStage,
    _with_shown_pictures,
)
from lance_video.transcribe import map_text_to_window
from lance_video.vlm import VLMError
from tests._fakes import FakeVLM, fake_text_embedder, fake_transcriber, fake_vision_embedder


def _build_ctx(tmp_path: Path, fixture_video: Path) -> PipelineContext:
    cfg = Config(
        segmentation=SegmentationConfig(
            strategy="fixed", segment_seconds=2.0, overlap_seconds=0.0, merge_short_tail=False
        ),
        frames=FrameSamplingConfig(max_long_edge=128, jpeg_quality=60),
        db_path=tmp_path / "db",
    )
    db = store.connect(cfg.db_path)
    tables = store.ensure_tables(db)
    return PipelineContext(
        path=fixture_video,
        root=fixture_video.parent,
        cfg=cfg,
        tables=tables,
        transcriber=fake_transcriber(),
        text_embedder=fake_text_embedder(),
        vision_embedder=fake_vision_embedder(),
    )


def test_default_stages_in_documented_order() -> None:
    names = [s.name for s in DEFAULT_STAGES]
    assert names == [
        "probe",
        "transcribe",
        "segment",
        "clip",
        "frame",
        "embed_text",
        "embed_vision",
        "write",
    ]


def test_probe_then_segment_populates_context(tmp_path: Path, fixture_video: Path) -> None:
    ctx = _build_ctx(tmp_path, fixture_video)
    ProbeStage().run(ctx)
    assert ctx.meta is not None
    assert ctx.meta.duration_s == pytest.approx(10.0, abs=0.1)

    TranscribeStage().run(ctx)
    assert ctx.transcript is not None
    assert len(ctx.transcript.words) == 5  # fake transcriber emits 5 words

    SegmentStage().run(ctx)
    assert len(ctx.segments) == 5
    assert ctx.segments[0].start_s == 0.0
    # Each working segment carries the text mapped from the transcript.
    assert any(s.text for s in ctx.segments)


def test_probe_idempotency_flag_short_circuits_downstream(
    tmp_path: Path, fixture_video: Path
) -> None:
    ctx = _build_ctx(tmp_path, fixture_video)
    # Pre-populate the table with a matching video row.
    from datetime import UTC, datetime

    from lance_video.store import VideoRow, upsert_video, video_id_for_path

    upsert_video(
        ctx.tables,
        VideoRow(
            video_id=video_id_for_path(fixture_video),
            source_path=str(fixture_video.resolve()),
            relative_path=fixture_video.name,
            duration_s=10.0,
            fps=30.0,
            width=320,
            height=240,
            codec="h264",
            size_bytes=fixture_video.stat().st_size,
            ingested_at=datetime.now(UTC),
            segment_seconds=ctx.cfg.segmentation.segment_seconds,
            overlap_seconds=ctx.cfg.segmentation.overlap_seconds,
            transcript_full="",
        ),
    )

    result = ProbeStage().run(ctx)
    assert result.skipped is True
    assert ctx.skipped is True

    # All downstream stages should report not-ready while skipped is set.
    assert not TranscribeStage().is_ready(ctx)
    assert not SegmentStage().is_ready(ctx)
    assert not WriteStage().is_ready(ctx)


def test_force_overrides_idempotency(tmp_path: Path, fixture_video: Path) -> None:
    ctx = _build_ctx(tmp_path, fixture_video)
    ctx.force = True

    from datetime import UTC, datetime

    from lance_video.store import VideoRow, upsert_video, video_id_for_path

    upsert_video(
        ctx.tables,
        VideoRow(
            video_id=video_id_for_path(fixture_video),
            source_path=str(fixture_video.resolve()),
            relative_path=fixture_video.name,
            duration_s=10.0,
            fps=30.0,
            width=320,
            height=240,
            codec="h264",
            size_bytes=fixture_video.stat().st_size,
            ingested_at=datetime.now(UTC),
            segment_seconds=ctx.cfg.segmentation.segment_seconds,
            overlap_seconds=ctx.cfg.segmentation.overlap_seconds,
            transcript_full="",
        ),
    )

    result = ProbeStage().run(ctx)
    assert not result.skipped
    assert not ctx.skipped


def test_embed_stages_require_inputs(tmp_path: Path, fixture_video: Path) -> None:
    ctx = _build_ctx(tmp_path, fixture_video)
    # No segments yet → embed stages are not ready.
    assert not EmbedTextStage().is_ready(ctx)
    assert not EmbedVisionStage().is_ready(ctx)

    ProbeStage().run(ctx)
    TranscribeStage().run(ctx)
    SegmentStage().run(ctx)
    # Segments exist but frame images don't yet → vision stage still not ready.
    assert EmbedTextStage().is_ready(ctx)  # only needs text
    assert not EmbedVisionStage().is_ready(ctx)  # needs frame images

    FrameStage().run(ctx)
    assert EmbedVisionStage().is_ready(ctx)


def test_write_stage_requires_all_segment_fields(tmp_path: Path, fixture_video: Path) -> None:
    ctx = _build_ctx(tmp_path, fixture_video)
    for stage in DEFAULT_STAGES[:-1]:
        stage.run(ctx)
    # All upstream stages have populated the segment fields.
    assert WriteStage().is_ready(ctx)
    WriteStage().run(ctx)
    assert ctx.tables.segments.count_rows() == 5


# -- map_text_to_window unit tests --------------------------------------------


def test_map_text_to_window_overlap() -> None:
    tr = Transcript(
        words=[
            TranscriptWord(word="alpha", start=0.0, end=1.0),
            TranscriptWord(word="beta.", start=1.5, end=2.5),
            TranscriptWord(word="gamma", start=3.0, end=4.0),
        ]
    )
    assert map_text_to_window(tr, 0.0, 2.0) == "alpha beta."
    assert map_text_to_window(tr, 1.0, 3.0) == "beta."
    assert map_text_to_window(tr, 4.0, 5.0) == ""


def test_map_text_to_window_strips_whitespace() -> None:
    tr = Transcript(
        words=[
            TranscriptWord(word="  hi  ", start=0.0, end=0.5),
            TranscriptWord(word=" ", start=0.5, end=1.0),
        ]
    )
    assert map_text_to_window(tr, 0.0, 1.0) == "hi"


# -- using ingest root for completeness ---------------------------------------


@pytest.fixture
def ingest_root(tmp_path: Path, fixture_video: Path) -> Path:
    root = tmp_path / "stages_root"
    root.mkdir()
    shutil.copy(fixture_video, root / "vid.mp4")
    return root


def test_embed_text_stage_rejects_vector_count_mismatch(
    tmp_path: Path, fixture_video: Path
) -> None:
    import numpy as np

    ctx = _build_ctx(tmp_path, fixture_video)
    ProbeStage().run(ctx)
    TranscribeStage().run(ctx)
    SegmentStage().run(ctx)

    class _BadTextEmbedder:
        def encode(self, _texts: list[str], **_: object) -> np.ndarray:
            return np.zeros((1, 1024), dtype=np.float32)

    ctx.text_embedder = E5Embedder("bad", "cpu", _BadTextEmbedder())
    with pytest.raises(RuntimeError, match="text embedder returned 1 vectors"):
        EmbedTextStage().run(ctx)


def test_embed_vision_stage_rejects_vector_count_mismatch(
    tmp_path: Path, fixture_video: Path
) -> None:
    import numpy as np

    ctx = _build_ctx(tmp_path, fixture_video)
    ProbeStage().run(ctx)
    TranscribeStage().run(ctx)
    SegmentStage().run(ctx)
    FrameStage().run(ctx)

    class _BadVisionEmbedder:
        model_name = "bad"

        def encode_images(self, _images: list[object]) -> np.ndarray:
            return np.zeros((1, 1152), dtype=np.float32)

    ctx.vision_embedder = _BadVisionEmbedder()  # type: ignore[assignment]
    with pytest.raises(RuntimeError, match="vision embedder returned 1 vectors"):
        EmbedVisionStage().run(ctx)


def test_write_stage_relative_path_for_outside_root(tmp_path: Path, fixture_video: Path) -> None:
    ctx = _build_ctx(tmp_path, fixture_video)
    unrelated_root = tmp_path / "other"
    unrelated_root.mkdir()
    ctx.root = unrelated_root
    for stage in DEFAULT_STAGES:
        stage.run(ctx)
    row = store.get_video(ctx.tables, store.video_id_for_path(fixture_video))
    assert row is not None
    assert row["relative_path"] == fixture_video.name


def test_write_stage_relative_path_for_single_file_root(
    tmp_path: Path, fixture_video: Path
) -> None:
    ctx = _build_ctx(tmp_path, fixture_video)
    ctx.root = fixture_video
    for stage in DEFAULT_STAGES:
        stage.run(ctx)
    row = store.get_video(ctx.tables, store.video_id_for_path(fixture_video))
    assert row is not None
    assert row["relative_path"] == fixture_video.name


def test_segment_stage_clamps_keyframe_position_one(tmp_path: Path, fixture_video: Path) -> None:
    ctx = _build_ctx(tmp_path, fixture_video)
    ctx.cfg = ctx.cfg.model_copy(update={"frames": FrameSamplingConfig(position=1.0)})
    ProbeStage().run(ctx)
    TranscribeStage().run(ctx)
    SegmentStage().run(ctx)
    assert ctx.meta is not None
    assert ctx.segments[-1].keyframe_t_s < ctx.meta.duration_s
    # Every keyframe stays inside its own half-open window, not just the last.
    assert all(s.start_s <= s.keyframe_t_s < s.end_s for s in ctx.segments)
    FrameStage().run(ctx)
    assert ctx.segments[-1].keyframe_jpeg is not None


def test_probe_idempotency_tolerates_float32_rounding(tmp_path: Path, fixture_video: Path) -> None:
    from datetime import UTC, datetime

    from lance_video.store import VideoRow, upsert_video, video_id_for_path

    ctx = _build_ctx(tmp_path, fixture_video)
    ctx.cfg = ctx.cfg.model_copy(
        update={
            "segmentation": SegmentationConfig(
                strategy="fixed", segment_seconds=100.3, overlap_seconds=0.0
            ),
        }
    )
    upsert_video(
        ctx.tables,
        VideoRow(
            video_id=video_id_for_path(fixture_video),
            source_path=str(fixture_video.resolve()),
            relative_path=fixture_video.name,
            duration_s=10.0,
            fps=30.0,
            width=320,
            height=240,
            codec="h264",
            size_bytes=fixture_video.stat().st_size,
            ingested_at=datetime.now(UTC),
            segment_seconds=100.3,  # round-trips through float32 with ~3e-6 error
            overlap_seconds=0.0,
            transcript_full="",
        ),
    )
    result = ProbeStage().run(ctx)
    assert result.skipped is True
    assert ctx.skipped is True


def test_segment_stage_rejects_zero_duration(
    tmp_path: Path, fixture_video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lance_video import probe as probe_mod
    from lance_video.models import VideoMeta
    from lance_video.pipeline import process_video

    ctx = _build_ctx(tmp_path, fixture_video)
    ctx.meta = VideoMeta(
        duration_s=0.0, fps=30.0, width=320, height=240, codec="h264", size_bytes=10
    )
    ctx.transcript = Transcript(words=[])
    with pytest.raises(ValueError, match="no segments computed"):
        SegmentStage().run(ctx)

    monkeypatch.setattr(
        probe_mod,
        "get_meta",
        lambda _p: VideoMeta(
            duration_s=0.0, fps=30.0, width=320, height=240, codec="h264", size_bytes=10
        ),
    )
    res = process_video(
        fixture_video,
        fixture_video.parent,
        ctx.cfg,
        ctx.tables,
        transcriber=fake_transcriber(),
        text_embedder=fake_text_embedder(),
        vision_embedder=fake_vision_embedder(),
    )
    assert not res.ok
    assert res.error is not None and "no segments computed" in res.error


def test_write_stage_failure_does_not_leave_orphan_video_row(
    tmp_path: Path, fixture_video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lance_video import stages as stages_mod

    ctx = _build_ctx(tmp_path, fixture_video)
    for stage in DEFAULT_STAGES[:-1]:
        stage.run(ctx)

    def _boom(*_a: object, **_kw: object) -> int:
        raise RuntimeError("segment write failed")

    monkeypatch.setattr(stages_mod, "upsert_segments", _boom)
    with pytest.raises(RuntimeError, match="segment write failed"):
        WriteStage().run(ctx)
    assert ctx.tables.videos.count_rows() == 0


def test_failed_reingest_is_not_treated_as_already_indexed(
    tmp_path: Path, fixture_video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lance_video import stages as stages_mod

    ctx = _build_ctx(tmp_path, fixture_video)
    for stage in DEFAULT_STAGES:
        stage.run(ctx)
    assert ProbeStage().run(ctx).skipped

    def _delete_then_fail(tables: store.StoreTables, rows: list[store.SegmentRow]) -> int:
        tables.segments.delete(f"video_id = '{rows[0].video_id}'")
        raise OSError("disk full")

    monkeypatch.setattr(stages_mod, "upsert_segments", _delete_then_fail)
    with pytest.raises(OSError, match="disk full"):
        WriteStage().run(ctx)

    ctx.skipped = False
    assert not ProbeStage().run(ctx).skipped, "the next ingest must redo the lost video"


def test_stage_notes_populated(
    tmp_path: Path, fixture_video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lance_video import stages as stages_mod
    from lance_video.stages import ClipStage, FrameStage

    ctx = _build_ctx(tmp_path, fixture_video)
    probe_res = ProbeStage().run(ctx)
    assert probe_res.note is not None
    assert "320x240" in probe_res.note
    assert "h264" in probe_res.note

    # Transcribe with language.
    tr_res = TranscribeStage().run(ctx)
    assert tr_res.note is not None and "words (" in tr_res.note

    # Transcribe silent (0 words, no language).
    class _SilentTranscriber:
        def transcribe(self, _path: Path) -> Transcript:
            return Transcript(words=[], language=None)

    ctx.transcriber = _SilentTranscriber()  # type: ignore[assignment]
    silent_res = TranscribeStage().run(ctx)
    assert silent_res.note == "0 words (no speech/audio)"

    # Transcribe with words and no language.
    class _NoLangTranscriber:
        def transcribe(self, _path: Path) -> Transcript:
            return Transcript(words=[TranscriptWord(word="hi", start=0.0, end=0.5)], language=None)

    ctx.transcriber = _NoLangTranscriber()  # type: ignore[assignment]
    nolang_res = TranscribeStage().run(ctx)
    assert nolang_res.note == "1 words"

    seg_res = SegmentStage().run(ctx)
    assert seg_res.note == "5 segments"

    # ClipStage KB and MB formatting.
    monkeypatch.setattr(stages_mod.clipper, "extract_clip_bytes", lambda *_a, **_kw: b"x" * 2048)
    clip_kb = ClipStage().run(ctx)
    assert clip_kb.note == "5 clips (10.0 KB)"

    monkeypatch.setattr(
        stages_mod.clipper, "extract_clip_bytes", lambda *_a, **_kw: b"x" * (300 * 1024)
    )
    clip_mb = ClipStage().run(ctx)
    assert clip_mb.note is not None and "MB)" in clip_mb.note

    frame_res = FrameStage().run(ctx)
    assert frame_res.note == "5 keyframes"

    et_res = EmbedTextStage().run(ctx)
    assert et_res.note == "5 text vectors"

    ev_res = EmbedVisionStage().run(ctx)
    assert ev_res.note == "5 visual vectors"

    # Probe force note includes video summary.
    ctx.force = True
    force_res = ProbeStage().run(ctx)
    assert force_res.note is not None and "320x240" in force_res.note


def test_stages_respect_cancel_event(
    tmp_path: Path, fixture_video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    from PIL import Image

    from lance_video.models import IngestCancelled
    from lance_video.stages import ClipStage, FrameStage

    ctx = _build_ctx(tmp_path, fixture_video)
    ProbeStage().run(ctx)
    ev = threading.Event()
    ev.set()
    ctx.cancel_event = ev

    # TranscribeStage forwards cancel_event only for WhisperTranscriber instances.
    called_cancel: list[object] = []

    def _cancel_transcribe(
        _path: Path, *, cancel_event: threading.Event | None = None
    ) -> Transcript:
        called_cancel.append(cancel_event)
        raise IngestCancelled("stopped")

    monkeypatch.setattr(ctx.transcriber, "transcribe", _cancel_transcribe)
    with pytest.raises(IngestCancelled):
        TranscribeStage().run(ctx)
    assert called_cancel == [ev]

    ctx.cancel_event = None
    monkeypatch.undo()
    TranscribeStage().run(ctx)
    SegmentStage().run(ctx)
    ctx.cancel_event = ev

    with pytest.raises(IngestCancelled):
        ClipStage().run(ctx)
    with pytest.raises(IngestCancelled):
        FrameStage().run(ctx)

    # Also test EmbedVisionStage forwards cancel_event to SigLIPEmbedder.
    ev_vis = threading.Event()
    ev_vis.set()
    ctx.cancel_event = ev_vis
    for s in ctx.segments:
        s.frame_image = Image.new("RGB", (8, 8))
    with pytest.raises(IngestCancelled):
        EmbedVisionStage().run(ctx)


def test_multiple_frames_per_segment_end_to_end(tmp_path: Path, fixture_video: Path) -> None:
    def ingest(n: int) -> PipelineContext:
        ctx = _build_ctx(tmp_path, fixture_video)
        ctx.cfg = ctx.cfg.model_copy(
            update={"frames": ctx.cfg.frames.model_copy(update={"frames_per_segment": n})}
        )
        for stage in DEFAULT_STAGES:
            assert stage.is_ready(ctx)
            stage.run(ctx)
            if ctx.skipped:
                break
        return ctx

    vid = store.video_id_for_path(fixture_video)
    ctx = ingest(3)
    assert ctx.tables.segments.count_rows() == 5
    assert ctx.tables.frames.count_rows() == 10
    found = store.read_video_keyframes(ctx.tables, vid)
    assert [f.idx for f in found] == [i for i in range(5) for _ in range(3)]
    assert all(f.start_s <= f.t_s < f.end_s for f in found)
    assert [f.t_s for f in found] == sorted(f.t_s for f in found)

    # Same setting is a no-op; a different one re-ingests and leaves no stale frames.
    assert ingest(3).skipped
    again = ingest(1)
    assert not again.skipped
    assert again.tables.frames.count_rows() == 0
    assert again.tables.segments.count_rows() == 5


def _run_all(ctx: PipelineContext) -> PipelineContext:
    for stage in DEFAULT_STAGES:
        stage.run(ctx)
        if ctx.skipped:
            break
    return ctx


def test_semantic_strategy_end_to_end(
    tmp_path: Path, fixture_video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vlm = FakeVLM([0, 1])
    monkeypatch.setattr("lance_video.stages.LocalVLM", lambda *_: vlm)

    def ingest(cfg: SegmentationConfig) -> PipelineContext:
        ctx = _build_ctx(tmp_path, fixture_video)
        ctx.cfg = ctx.cfg.model_copy(update={"segmentation": cfg})
        return _run_all(ctx)

    vid = store.video_id_for_path(fixture_video)
    ctx = ingest(SegmentationConfig())
    assert ctx.meta is not None and ctx.transcript is not None
    assert ctx.segments[0].start_s == 0.0 and ctx.segments[-1].end_s == ctx.meta.duration_s
    timeline = store.get_timeline(ctx.tables, vid)
    assert timeline is not None
    assert timeline.segment_strategy == "semantic"
    assert timeline.words == ctx.transcript.words
    assert timeline.shots == ctx.shots and len(timeline.shots) == 4
    assert [t.title for t in timeline.topics] == [f"T{i}" for i in range(len(ctx.segments))]
    # The fixture shows five colors, and each gets a frame wherever the cuts fall.
    assert sum(1 + len(s.extra_frames) for s in ctx.segments) >= 5
    hits = search.search_text(ctx.tables, ctx.text_embedder, "anything", limit=5)
    assert {h.title for h in hits} == {t.title for t in timeline.topics}
    mind_map = store.get_mind_map(ctx.tables, vid)
    assert mind_map is not None and mind_map == ctx.mind_map
    assert mind_map.themes[0].segments == list(range(len(ctx.segments)))

    # Fixed-only options don't matter, so changing one doesn't redo the work.
    assert ingest(SegmentationConfig(segment_seconds=7.0)).skipped
    assert not ingest(SegmentationConfig(strategy="fixed", segment_seconds=2.0)).skipped
    fixed = store.get_timeline(ctx.tables, vid)
    assert fixed is not None and fixed.topics == []
    assert store.get_mind_map(ctx.tables, vid) is None
    store.delete_video(ctx.tables, vid)
    assert store.get_timeline(ctx.tables, vid) is None


def test_failed_mind_map_does_not_lose_the_segments(
    tmp_path: Path, fixture_video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _fail(*_: object) -> None:
        raise VLMError("cut off")

    monkeypatch.setattr("lance_video.stages.LocalVLM", lambda *_: FakeVLM([0]))
    monkeypatch.setattr("lance_video.stages.build_mind_map", _fail)
    ctx = _build_ctx(tmp_path, fixture_video)
    ctx.cfg = ctx.cfg.model_copy(update={"segmentation": SegmentationConfig()})
    _run_all(ctx)
    assert ctx.tables.segments.count_rows() == len(ctx.segments) > 0
    assert ctx.tables.mind_maps.count_rows() == 0


def test_semantic_fails_before_transcribing_without_a_server(
    tmp_path: Path, fixture_video: Path
) -> None:
    ctx = _build_ctx(tmp_path, fixture_video)
    ctx.cfg = ctx.cfg.model_copy(
        update={"segmentation": SegmentationConfig(), "vlm_url": "http://127.0.0.1:9"}
    )
    with pytest.raises(VLMError, match="is llama-server or"):
        ProbeStage().run(ctx)


def test_pictures_can_be_left_out(
    tmp_path: Path, fixture_video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vlm = FakeVLM([0])
    monkeypatch.setattr("lance_video.stages.LocalVLM", lambda *_: vlm)
    ctx = _build_ctx(tmp_path, fixture_video)
    ctx.cfg = ctx.cfg.model_copy(
        update={"segmentation": SegmentationConfig(describe_pictures=False)}
    )
    for stage in DEFAULT_STAGES[:3]:
        stage.run(ctx)
    assert vlm.prompts and not any("pictures from one video" in p for p in vlm.prompts)


def test_every_shot_gets_a_frame_up_to_the_cap() -> None:
    shots = [ShotChange(4.8, 0.4), ShotChange(8.0, 0.4)]
    # 5.0 already shows the second shot; 4.5 is close to it but a different picture.
    assert _with_shown_pictures(5.0, [], [4.5, 5.8, 9.0], shots) == [4.5, 9.0]

    shots = [ShotChange(float(t), 0.4) for t in range(3, 100, 3)]
    times = _with_shown_pictures(50.0, [], [t + 0.5 for t in range(0, 100, 3)], shots)
    assert len(times) == MAX_FRAMES_PER_SEGMENT - 1
    assert min(times) < 10 and max(times) > 90


def test_long_text_is_embedded_whole(tmp_path: Path, fixture_video: Path) -> None:
    ctx = _build_ctx(tmp_path, fixture_video)
    start = "word " * 400
    ctx.segments = [
        WorkingSegment(video_id="v", idx=i, start_s=0, end_s=1, keyframe_t_s=0, text=text)
        for i, text in enumerate([start + "cats", start + "dogs", "short", ""])
    ]
    EmbedTextStage().run(ctx)
    vecs = [s.text_embedding for s in ctx.segments]
    assert all(v is not None and np.linalg.norm(v) == pytest.approx(1.0) for v in vecs)
    assert not np.allclose(vecs[0], vecs[1])
    np.testing.assert_allclose(vecs[2], ctx.text_embedder.encode_passages(["short"])[0], rtol=1e-5)
