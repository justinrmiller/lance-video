from __future__ import annotations

import pyarrow as pa

# Canonical dimension constants. Imported wherever they're needed — never
# hardcoded in two places. The embedder modules re-export these.
TEXT_EMBED_DIM = 1024  # intfloat/multilingual-e5-large-instruct
VISION_EMBED_DIM = 1152  # google/siglip2-so400m-patch14-384 (same dim as SigLIP 1)

VIDEOS_TABLE = "videos"
SEGMENTS_TABLE = "segments"
FRAMES_TABLE = "frames"
TIMELINES_TABLE = "timelines"
MIND_MAPS_TABLE = "mind_maps"
METADATA_TABLE = "_metadata"

# Blob storage opt-in: tagging a `large_binary` column with
# `lance-encoding:blob=true` tells Lance to store the payload out-of-line so
# large values don't bloat columnar scans. Reads go through `Dataset.take_blobs`.
# On Lance file format <= 2.1 this produces Blob V1; `lancedb` 0.42+ defaults
# new tables to format 2.2 and automatically promotes `lance-encoding:blob=true`
# columns to adaptive Blob V2 (`lance.blob.v2`). `Dataset.take_blobs` reads both,
# and keeping the metadata tag preserves compatibility with older 2.1 stores.
_BLOB_METADATA = {"lance-encoding:blob": "true"}


videos_schema = pa.schema(
    [
        pa.field("video_id", pa.string()),  # sha256(absolute_path)[:16]
        pa.field("source_path", pa.string()),
        pa.field("relative_path", pa.string()),
        pa.field("duration_s", pa.float32()),
        pa.field("fps", pa.float32()),
        pa.field("width", pa.int32()),
        pa.field("height", pa.int32()),
        pa.field("codec", pa.string()),
        pa.field("size_bytes", pa.int64()),
        pa.field("ingested_at", pa.timestamp("us")),
        pa.field("segment_seconds", pa.float32()),
        pa.field("overlap_seconds", pa.float32()),
        pa.field("transcript_full", pa.string()),
    ]
)


segments_schema = pa.schema(
    [
        pa.field("segment_id", pa.string()),  # f"{video_id}:{idx:06d}"
        pa.field("video_id", pa.string()),
        pa.field("idx", pa.int32()),
        pa.field("start_s", pa.float32()),
        pa.field("end_s", pa.float32()),
        pa.field("keyframe_t_s", pa.float32()),
        pa.field("text", pa.string()),
        pa.field("text_embedding", pa.list_(pa.float32(), TEXT_EMBED_DIM)),
        pa.field("visual_embedding", pa.list_(pa.float32(), VISION_EMBED_DIM)),
        pa.field("clip_bytes", pa.large_binary(), metadata=_BLOB_METADATA),
        pa.field("keyframe_jpeg", pa.large_binary(), metadata=_BLOB_METADATA),
    ]
)


# Additional frames for segments sampled with `frames_per_segment > 1`. The main
# keyframe stays on `segments`, so single-frame stores leave this empty. Column
# names shared with `segments` mean the same thing, which lets one SQL filter
# apply to both tables; `keyframe_t_s` is this frame's own timestamp.
frames_schema = pa.schema(
    [
        pa.field("segment_id", pa.string()),
        pa.field("video_id", pa.string()),
        pa.field("idx", pa.int32()),
        pa.field("start_s", pa.float32()),
        pa.field("end_s", pa.float32()),
        pa.field("keyframe_t_s", pa.float32()),
        pa.field("text", pa.string()),
        pa.field("frames_per_segment", pa.int32()),  # setting used at ingest
        pa.field("visual_embedding", pa.list_(pa.float32(), VISION_EMBED_DIM)),
        pa.field("keyframe_jpeg", pa.large_binary(), metadata=_BLOB_METADATA),
    ]
)


# One row per video: what was heard and seen when, plus how it was segmented.
timelines_schema = pa.schema(
    [
        pa.field("video_id", pa.string()),
        pa.field("segment_strategy", pa.string()),
        pa.field(
            "words",
            pa.list_(
                pa.struct(
                    [
                        pa.field("word", pa.string()),
                        pa.field("start", pa.float64()),
                        pa.field("end", pa.float64()),
                    ]
                )
            ),
        ),
        pa.field(
            "shots",
            pa.list_(pa.struct([pa.field("t_s", pa.float64()), pa.field("score", pa.float64())])),
        ),
        # What each segment is about, in `idx` order. Empty for fixed segments.
        pa.field(
            "topics",
            pa.list_(pa.struct([pa.field("title", pa.string()), pa.field("summary", pa.string())])),
        ),
    ]
)


# One row per video with a mind map: its segments grouped into themes.
mind_maps_schema = pa.schema(
    [
        pa.field("video_id", pa.string()),
        pa.field("summary", pa.string()),
        pa.field(
            "themes",
            pa.list_(
                pa.struct(
                    [
                        pa.field("title", pa.string()),
                        pa.field("summary", pa.string()),
                        pa.field("segments", pa.list_(pa.int32())),  # `idx` values
                    ]
                )
            ),
        ),
    ]
)


# Small free-form key/value table used to persist things like the embedding
# model identifiers the DB was built with. This is what `info` reads and what
# re-ingest checks against to detect a model swap.
metadata_schema = pa.schema(
    [
        pa.field("key", pa.string()),
        pa.field("value", pa.string()),
    ]
)
