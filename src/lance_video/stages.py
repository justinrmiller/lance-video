from __future__ import annotations

import bisect
import logging
import math
import textwrap
import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image

from lance_video import clipper, frames, probe
from lance_video.config import MAX_FRAMES_PER_SEGMENT, Config, FrameSamplingConfig
from lance_video.embed_text import E5Embedder
from lance_video.embed_vision import SigLIPEmbedder
from lance_video.mindmap import build_mind_map
from lance_video.models import IngestCancelled, Transcript, TranscriptWord, VideoMeta
from lance_video.segmenter import compute_segments
from lance_video.semantic_segmenter import (
    Part,
    describe_pictures,
    find_moments,
    picture_times,
    semantic_parts,
)
from lance_video.shots import ShotChange, detect_shot_changes
from lance_video.store import (
    FrameRow,
    MindMap,
    SegmentRow,
    StoreTables,
    Timeline,
    Topic,
    VideoRow,
    delete_video,
    get_timeline,
    get_video,
    segment_id_for,
    stored_frames_per_segment,
    upsert_frames,
    upsert_mind_map,
    upsert_segments,
    upsert_timeline,
    upsert_video,
    video_id_for_path,
)
from lance_video.transcribe import WhisperTranscriber, map_text_to_window
from lance_video.vlm import LocalVLM, VLMError

logger = logging.getLogger(__name__)


@dataclass
class WorkingFrame:
    """In-memory builder for one extra frame of a segment."""

    t_s: float
    jpeg: bytes | None = None
    image: Image.Image | None = None
    embedding: np.ndarray | None = None


@dataclass
class WorkingSegment:
    """In-memory builder for one segment row. Stages mutate it as they run."""

    video_id: str
    idx: int
    start_s: float
    end_s: float
    keyframe_t_s: float
    text: str = ""
    topic: Topic | None = None
    clip_bytes: bytes | None = None
    keyframe_jpeg: bytes | None = None
    frame_image: Image.Image | None = None
    text_embedding: np.ndarray | None = None
    visual_embedding: np.ndarray | None = None
    extra_frames: list[WorkingFrame] = field(default_factory=list)


@dataclass
class PipelineContext:
    """Per-video state that accumulates across stages.

    A fresh context is built for each video processed; stages mutate it in
    place. The UI is expected to support running one stage at a time against
    a partially-populated context, hence `is_ready` on each stage.
    """

    path: Path
    root: Path
    cfg: Config
    tables: StoreTables
    transcriber: WhisperTranscriber
    text_embedder: E5Embedder
    vision_embedder: SigLIPEmbedder
    force: bool = False
    cancel_event: threading.Event | None = None

    meta: VideoMeta | None = None
    transcript: Transcript | None = None
    shots: list[ShotChange] = field(default_factory=list)
    segments: list[WorkingSegment] = field(default_factory=list)
    mind_map: MindMap | None = None
    skipped: bool = False
    skip_reason: str | None = None

    def check_cancelled(self) -> None:
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise IngestCancelled("ingest cancelled")


@dataclass
class StageResult:
    ok: bool
    skipped: bool = False
    note: str | None = None


class Stage(Protocol):
    name: str

    def is_ready(self, ctx: PipelineContext) -> bool: ...
    def run(self, ctx: PipelineContext) -> StageResult: ...


def _vlm(ctx: PipelineContext) -> LocalVLM:
    return LocalVLM(ctx.cfg.vlm_url, ctx.cfg.vlm_model)


# -- concrete stages ----------------------------------------------------------


class ProbeStage:
    name = "probe"

    def is_ready(self, ctx: PipelineContext) -> bool:
        return ctx.path.exists()

    def run(self, ctx: PipelineContext) -> StageResult:
        ctx.meta = probe.get_meta(ctx.path)
        result = self._check_existing(ctx, ctx.meta)
        if not result.skipped and ctx.cfg.segmentation.strategy == "semantic":
            _vlm(ctx).check(ctx.check_cancelled)  # fail now rather than after transcribing
        return result

    def _check_existing(self, ctx: PipelineContext, meta: VideoMeta) -> StageResult:
        summary = f"{meta.duration_s:.1f}s, {meta.width}x{meta.height} {meta.codec}"

        # Idempotency check: if a row for this video already exists
        # and was built with the same segment knobs, skip everything downstream
        # unless --force.
        if ctx.force:
            return StageResult(ok=True, note=summary)

        vid = video_id_for_path(ctx.path)
        existing = get_video(ctx.tables, vid)
        if existing is None:
            return StageResult(ok=True, note=summary)

        same_segment = math.isclose(
            float(existing["segment_seconds"]),
            ctx.cfg.segmentation.segment_seconds,
            rel_tol=1e-5,
            abs_tol=1e-5,
        )
        same_overlap = math.isclose(
            float(existing["overlap_seconds"]),
            ctx.cfg.segmentation.overlap_seconds,
            rel_tol=1e-5,
            abs_tol=1e-5,
        )
        same_frames = (
            stored_frames_per_segment(ctx.tables, vid) == ctx.cfg.frames.frames_per_segment
        )
        timeline = get_timeline(ctx.tables, vid)
        stored_strategy = timeline.segment_strategy if timeline else "fixed"
        strategy = ctx.cfg.segmentation.strategy
        # Lengths and overlaps mean nothing to semantic segments.
        same_windows = strategy == "semantic" or (same_segment and same_overlap)
        if stored_strategy == strategy and same_windows and same_frames:
            ctx.skipped = True
            ctx.skip_reason = "already indexed"
            return StageResult(ok=True, skipped=True, note=f"{summary} — already indexed")
        return StageResult(ok=True, note=f"{summary} — re-segmenting (config changed)")


class TranscribeStage:
    name = "transcribe"

    def is_ready(self, ctx: PipelineContext) -> bool:
        return ctx.meta is not None and not ctx.skipped

    def run(self, ctx: PipelineContext) -> StageResult:
        if ctx.cancel_event is not None and isinstance(ctx.transcriber, WhisperTranscriber):
            ctx.transcript = ctx.transcriber.transcribe(ctx.path, cancel_event=ctx.cancel_event)
        else:
            ctx.transcript = ctx.transcriber.transcribe(ctx.path)
        n_words = len(ctx.transcript.words)
        if ctx.transcript.language:
            note = f"{n_words} words ({ctx.transcript.language})"
        elif n_words == 0:
            note = "0 words (no speech/audio)"
        else:
            note = f"{n_words} words"
        return StageResult(ok=True, note=note)


# Large enough for the model to read slide text.
_DESCRIBED_FRAMES = FrameSamplingConfig(max_long_edge=768)


def _with_shown_pictures(
    main_t: float, extras: list[float], shown: list[float], shots: list[ShotChange]
) -> list[float]:
    """Add a frame for each shot in a segment that has none, so visual search finds them all.

    `shown` has one time per shot within the segment.

    Beyond `MAX_FRAMES_PER_SEGMENT` in total, an even spread of the pictures is kept.
    """
    taken = [main_t, *extras]

    def shot_at(t: float) -> int:
        return bisect.bisect_right(shots, t, key=lambda s: s.t_s)

    covered = {shot_at(t) for t in taken}
    new = [t for t in shown if shot_at(t) not in covered]
    room = MAX_FRAMES_PER_SEGMENT - len(taken)
    if len(new) > room:
        new = [new[(2 * k + 1) * len(new) // (2 * room)] for k in range(room)]
    return sorted([*extras, *new])


class SegmentStage:
    name = "segment"

    def is_ready(self, ctx: PipelineContext) -> bool:
        return ctx.meta is not None and ctx.transcript is not None and not ctx.skipped

    def run(self, ctx: PipelineContext) -> StageResult:
        assert ctx.meta is not None and ctx.transcript is not None
        cfg = ctx.cfg.segmentation
        words = ctx.transcript.words
        n_moments = 0
        if cfg.strategy == "semantic":
            ctx.shots = detect_shot_changes(ctx.path, cancel_event=ctx.cancel_event)
            parts, n_moments = self._semantic_parts(ctx, ctx.meta, words)
        else:
            parts = [Part(a, b) for a, b in compute_segments(ctx.meta.duration_s, cfg, words)]
        if not parts:
            raise ValueError(
                f"no segments computed for {ctx.path} (duration_s={ctx.meta.duration_s})"
            )
        vid = video_id_for_path(ctx.path)
        frame_eps = (1.0 / ctx.meta.fps) if ctx.meta.fps > 0 else 0.05
        out: list[WorkingSegment] = []
        shown = picture_times(ctx.meta.duration_s, ctx.shots) if ctx.shots else []
        for i, part in enumerate(parts):
            start, end = part.start_s, part.end_s
            keyframe_t, extra_ts = frames.sample_times(
                start, end, ctx.cfg.frames, frame_eps=frame_eps
            )
            extra_ts = _with_shown_pictures(
                keyframe_t, extra_ts, [t for t in shown if start <= t < end - frame_eps], ctx.shots
            )
            text = map_text_to_window(ctx.transcript, start, end)
            out.append(
                WorkingSegment(
                    video_id=vid,
                    idx=i,
                    start_s=start,
                    end_s=end,
                    keyframe_t_s=keyframe_t,
                    text=text,
                    topic=Topic(part.title, part.summary) if cfg.strategy == "semantic" else None,
                    extra_frames=[WorkingFrame(t_s=t) for t in extra_ts],
                )
            )
        ctx.segments = out
        note = f"{len(out)} segments"
        if cfg.strategy == "semantic":
            note += f" from {n_moments} sentences and shots"
            ctx.check_cancelled()
            topics = [s.topic for s in out if s.topic is not None]
            try:
                ctx.mind_map = build_mind_map(_vlm(ctx), vid, topics)
                note += f", {len(ctx.mind_map.themes)} themes"
            except VLMError as exc:
                # The segments are fine without it, and it can be built later.
                logger.warning("no mind map for %s: %s", ctx.path, exc)
        return StageResult(ok=True, note=note)

    def _semantic_parts(
        self, ctx: PipelineContext, meta: VideoMeta, words: list[TranscriptWord]
    ) -> tuple[list[Part], int]:
        vlm = _vlm(ctx)
        pictures: list[str] = []
        if ctx.cfg.segmentation.describe_pictures:
            jpegs = []
            for t in picture_times(meta.duration_s, ctx.shots):
                ctx.check_cancelled()
                jpegs.append(frames.extract_keyframe(ctx.path, t, _DESCRIBED_FRAMES)[0])
            pictures = describe_pictures(vlm, jpegs, check_cancelled=ctx.check_cancelled)
        moments = find_moments(meta.duration_s, words, ctx.shots, pictures)
        parts = semantic_parts(vlm, meta.duration_s, moments, check_cancelled=ctx.check_cancelled)
        return parts, len(moments)


class ClipStage:
    name = "clip"

    def is_ready(self, ctx: PipelineContext) -> bool:
        return bool(ctx.segments) and not ctx.skipped

    def run(self, ctx: PipelineContext) -> StageResult:
        for s in ctx.segments:
            ctx.check_cancelled()
            # precise=True so the stored clip starts exactly at s.start_s and
            # aligns with the transcript text mapped to the same window (stream
            # copy would snap the start to the nearest preceding keyframe).
            s.clip_bytes = clipper.extract_clip_bytes(ctx.path, s.start_s, s.end_s, precise=True)
        total_bytes = sum(len(s.clip_bytes or b"") for s in ctx.segments)
        size_str = (
            f"{total_bytes / (1024 * 1024):.1f} MB"
            if total_bytes >= 1024 * 1024
            else f"{total_bytes / 1024:.1f} KB"
        )
        return StageResult(ok=True, note=f"{len(ctx.segments)} clips ({size_str})")


class FrameStage:
    name = "frame"

    def is_ready(self, ctx: PipelineContext) -> bool:
        return bool(ctx.segments) and not ctx.skipped

    def run(self, ctx: PipelineContext) -> StageResult:
        for s in ctx.segments:
            ctx.check_cancelled()
            jpeg, image = frames.extract_keyframe(ctx.path, s.keyframe_t_s, ctx.cfg.frames)
            s.keyframe_jpeg = jpeg
            s.frame_image = image
            for f in s.extra_frames:
                ctx.check_cancelled()
                f.jpeg, f.image = frames.extract_keyframe(ctx.path, f.t_s, ctx.cfg.frames)
        n_frames = sum(1 + len(s.extra_frames) for s in ctx.segments)
        return StageResult(ok=True, note=f"{n_frames} keyframes")


# The text model ignores everything past 512 tokens, so longer text is embedded in
# pieces of this size and averaged.
_PASSAGE_CHARS = 1000


def _passages(segment: WorkingSegment) -> list[str]:
    text = segment.text
    if segment.topic is not None:
        text = f"{segment.topic.title}. {segment.topic.summary} {text}".strip()
    return textwrap.wrap(text, _PASSAGE_CHARS) if len(text) > _PASSAGE_CHARS else [text]


class EmbedTextStage:
    name = "embed_text"

    def is_ready(self, ctx: PipelineContext) -> bool:
        return bool(ctx.segments) and not ctx.skipped

    def run(self, ctx: PipelineContext) -> StageResult:
        passages = [_passages(s) for s in ctx.segments]
        flat = [p for group in passages for p in group]
        vecs = ctx.text_embedder.encode_passages(flat)
        if vecs.shape[0] != len(flat):
            raise RuntimeError(
                f"text embedder returned {vecs.shape[0]} vectors for {len(flat)} passages"
            )
        first = 0
        for s, group in zip(ctx.segments, passages, strict=True):
            mean = np.mean(vecs[first : first + len(group)], axis=0)
            s.text_embedding = np.asarray(mean / (np.linalg.norm(mean) or 1.0), dtype=np.float32)
            first += len(group)
        return StageResult(ok=True, note=f"{len(ctx.segments)} text vectors")


class EmbedVisionStage:
    name = "embed_vision"

    def is_ready(self, ctx: PipelineContext) -> bool:
        return (
            bool(ctx.segments)
            and not ctx.skipped
            and all(
                s.frame_image is not None and all(f.image is not None for f in s.extra_frames)
                for s in ctx.segments
            )
        )

    def run(self, ctx: PipelineContext) -> StageResult:
        extras = [f for s in ctx.segments for f in s.extra_frames]
        images: list[Image.Image | bytes] = [
            s.frame_image for s in ctx.segments if s.frame_image is not None
        ]
        images += [f.image for f in extras if f.image is not None]
        if ctx.cancel_event is not None and isinstance(ctx.vision_embedder, SigLIPEmbedder):
            vecs = ctx.vision_embedder.encode_images(images, cancel_event=ctx.cancel_event)
        else:
            vecs = ctx.vision_embedder.encode_images(images)
        if vecs.shape[0] != len(images):
            raise RuntimeError(
                f"vision embedder returned {vecs.shape[0]} vectors for {len(images)} frames"
            )
        n = len(ctx.segments)
        for s, v in zip(ctx.segments, vecs[:n], strict=True):
            s.visual_embedding = np.asarray(v, dtype=np.float32)
        for f, v in zip(extras, vecs[n:], strict=True):
            f.embedding = np.asarray(v, dtype=np.float32)
        return StageResult(ok=True, note=f"{len(images)} visual vectors")


class WriteStage:
    name = "write"

    def is_ready(self, ctx: PipelineContext) -> bool:
        if not ctx.segments or ctx.skipped:
            return False
        return all(
            s.clip_bytes is not None
            and s.keyframe_jpeg is not None
            and s.text_embedding is not None
            and s.visual_embedding is not None
            and all(f.jpeg is not None and f.embedding is not None for f in s.extra_frames)
            for s in ctx.segments
        )

    def run(self, ctx: PipelineContext) -> StageResult:
        assert ctx.meta is not None
        assert ctx.transcript is not None

        vid = video_id_for_path(ctx.path)
        absolute = ctx.path.resolve()
        root_resolved = ctx.root.resolve()
        if root_resolved.is_file():
            relative = Path(ctx.path.name)
        else:
            try:
                relative = absolute.relative_to(root_resolved)
            except ValueError:
                relative = Path(ctx.path.name)

        semantic = ctx.cfg.segmentation.strategy == "semantic"
        video_row = VideoRow(
            video_id=vid,
            source_path=str(absolute),
            relative_path=str(relative),
            duration_s=ctx.meta.duration_s,
            fps=ctx.meta.fps,
            width=ctx.meta.width,
            height=ctx.meta.height,
            codec=ctx.meta.codec,
            size_bytes=ctx.meta.size_bytes,
            ingested_at=datetime.now(UTC),
            segment_seconds=0.0 if semantic else ctx.cfg.segmentation.segment_seconds,
            overlap_seconds=0.0 if semantic else ctx.cfg.segmentation.overlap_seconds,
            transcript_full=ctx.transcript.full_text,
        )
        seg_rows = []
        frame_rows = []
        for s in ctx.segments:
            assert s.clip_bytes is not None
            assert s.keyframe_jpeg is not None
            assert s.text_embedding is not None
            assert s.visual_embedding is not None
            seg_rows.append(
                SegmentRow(
                    segment_id=segment_id_for(vid, s.idx),
                    video_id=vid,
                    idx=s.idx,
                    start_s=s.start_s,
                    end_s=s.end_s,
                    keyframe_t_s=s.keyframe_t_s,
                    text=s.text,
                    text_embedding=s.text_embedding.tolist(),
                    visual_embedding=s.visual_embedding.tolist(),
                    clip_bytes=s.clip_bytes,
                    keyframe_jpeg=s.keyframe_jpeg,
                )
            )
            for f in s.extra_frames:
                assert f.jpeg is not None
                assert f.embedding is not None
                frame_rows.append(
                    FrameRow(
                        segment_id=segment_id_for(vid, s.idx),
                        video_id=vid,
                        idx=s.idx,
                        start_s=s.start_s,
                        end_s=s.end_s,
                        keyframe_t_s=f.t_s,
                        text=s.text,
                        frames_per_segment=ctx.cfg.frames.frames_per_segment,
                        visual_embedding=f.embedding.tolist(),
                        keyframe_jpeg=f.jpeg,
                    )
                )
        # Drop any previous version and write the `videos` row last. That row is
        # what marks a file as already indexed, so a failure part-way must not
        # leave one behind or later ingests would skip the incomplete video.
        delete_video(ctx.tables, vid)
        upsert_frames(ctx.tables, frame_rows)
        upsert_segments(ctx.tables, seg_rows)
        upsert_timeline(
            ctx.tables,
            Timeline(
                video_id=vid,
                segment_strategy=ctx.cfg.segmentation.strategy,
                words=ctx.transcript.words,
                shots=ctx.shots,
                topics=[s.topic for s in ctx.segments if s.topic is not None],
            ),
        )
        if ctx.mind_map is not None:
            upsert_mind_map(ctx.tables, ctx.mind_map)
        upsert_video(ctx.tables, video_row)
        return StageResult(ok=True, note=f"wrote {len(seg_rows)} segments")


DEFAULT_STAGES: list[Stage] = [
    ProbeStage(),
    TranscribeStage(),
    SegmentStage(),
    ClipStage(),
    FrameStage(),
    EmbedTextStage(),
    EmbedVisionStage(),
    WriteStage(),
]
