from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from lance_video import store
from lance_video.config import Config, FrameSamplingConfig, SegmentationConfig
from lance_video.models import Transcript, TranscriptWord
from lance_video.stages import (
    DEFAULT_STAGES,
    EmbedTextStage,
    EmbedVisionStage,
    FrameStage,
    PipelineContext,
    ProbeStage,
    SegmentStage,
    TranscribeStage,
    WriteStage,
)
from lance_video.transcribe import map_text_to_window
from tests._fakes import fake_text_embedder, fake_transcriber, fake_vision_embedder


def _build_ctx(tmp_path: Path, fixture_video: Path) -> PipelineContext:
    cfg = Config(
        segmentation=SegmentationConfig(
            segment_seconds=2.0, overlap_seconds=0.0, merge_short_tail=False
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
        model_name = "bad"

        def encode_passages(self, _texts: list[str]) -> np.ndarray:
            return np.zeros((1, 1024), dtype=np.float32)

    ctx.text_embedder = _BadTextEmbedder()  # type: ignore[assignment]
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
    FrameStage().run(ctx)
    assert ctx.segments[-1].keyframe_jpeg is not None


def test_probe_idempotency_tolerates_float32_rounding(tmp_path: Path, fixture_video: Path) -> None:
    from datetime import UTC, datetime

    from lance_video.store import VideoRow, upsert_video, video_id_for_path

    ctx = _build_ctx(tmp_path, fixture_video)
    ctx.cfg = ctx.cfg.model_copy(
        update={
            "segmentation": SegmentationConfig(segment_seconds=100.3, overlap_seconds=0.0),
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
