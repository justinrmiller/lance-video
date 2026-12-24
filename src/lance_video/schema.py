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
SCENE_CARDS_TABLE = "scene_cards"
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


# One row per analyzed segment: what it shows, as described by the local model.
scene_cards_schema = pa.schema(
    [
        pa.field("segment_id", pa.string()),
        pa.field("video_id", pa.string()),
        pa.field("idx", pa.int32()),
        pa.field("description", pa.string()),
        pa.field("kind", pa.string()),
        pa.field("place", pa.string()),
        pa.field("setting", pa.string()),
        pa.field("time_of_day", pa.string()),
        pa.field("mood", pa.string()),
        pa.field("people", pa.list_(pa.string())),
        pa.field("actions", pa.list_(pa.string())),
        pa.field("objects", pa.list_(pa.string())),
        pa.field("topics", pa.list_(pa.string())),
        pa.field("screen_text", pa.list_(pa.string())),
        pa.field("text", pa.string()),
        pa.field("text_embedding", pa.list_(pa.float32(), TEXT_EMBED_DIM)),
        pa.field("model", pa.string()),
        pa.field("prompt_version", pa.int32()),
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


# What each table and column holds, for people reading the schema in the UI.
TABLE_NOTES = {
    VIDEOS_TABLE: "One row per video.",
    SEGMENTS_TABLE: "One row per segment, with its clip, main keyframe and search vectors.",
    FRAMES_TABLE: "Frames beyond each segment's main keyframe, so visual search finds more.",
    TIMELINES_TABLE: "One row per video: what was heard and seen when, and each segment's topic.",
    MIND_MAPS_TABLE: "One row per video with a mind map.",
    SCENE_CARDS_TABLE: "One row per analyzed segment: what it shows, from `lance-video analyze`.",
    METADATA_TABLE: "Settings of the store itself.",
}

_SHARED_NOTES = {
    "video_id": "Derived from the file's full path",
    "segment_id": "`video_id`, a colon, then `idx` padded to six digits",
    "idx": "The segment's position in its video, from 0",
    "start_s": "Segment start, in seconds",
    "end_s": "Segment end, in seconds",
    "keyframe_t_s": "When the frame occurs, in seconds",
    "text": "What is said during the segment",
    "visual_embedding": "The frame as a vector, from the vision model",
    "keyframe_jpeg": "The frame's picture",
}

COLUMN_NOTES = {
    VIDEOS_TABLE: {
        **_SHARED_NOTES,
        "source_path": "Full path when ingested",
        "relative_path": "Path within the ingested folder",
        "duration_s": "Length, in seconds",
        "fps": "Frames per second",
        "width": "Picture width, in pixels",
        "height": "Picture height, in pixels",
        "codec": "Video codec",
        "size_bytes": "File size",
        "ingested_at": "When it was ingested (UTC)",
        "segment_seconds": "Length setting for `fixed`; 0 for `semantic`",
        "overlap_seconds": "Overlap setting for `fixed`; 0 for `semantic`",
        "transcript_full": "The whole transcript",
    },
    SEGMENTS_TABLE: {
        **_SHARED_NOTES,
        "text_embedding": "The text as a vector, from the text model",
        "clip_bytes": "The segment as an MP4",
    },
    FRAMES_TABLE: {
        **_SHARED_NOTES,
        "frames_per_segment": "The setting used at ingest",
    },
    TIMELINES_TABLE: {
        **_SHARED_NOTES,
        "segment_strategy": "`semantic` or `fixed`",
        "words": "Every word and when it is said",
        "shots": "When the picture changes, and how much (0 to 1)",
        "topics": "Each segment's title and summary, in `idx` order; empty for `fixed`",
    },
    MIND_MAPS_TABLE: {
        **_SHARED_NOTES,
        "summary": "What the whole video is about",
        "themes": "Its main themes, each with the `idx` of its segments",
    },
    SCENE_CARDS_TABLE: {
        **_SHARED_NOTES,
        "description": "What is seen and what happens",
        "kind": "Such as `dialogue`, `action` or `slide or screen`",
        "place": "The kind of place, or `unclear`",
        "setting": "`indoors`, `outdoors`, `both` or `unclear`",
        "time_of_day": "`day`, `night`, `dawn or dusk` or `unclear`",
        "mood": "Such as `tense` or `neutral`",
        "people": "Who is seen, described but not named",
        "actions": "What they do",
        "objects": "Notable things seen",
        "topics": "What it is about",
        "screen_text": "Words readable in the picture",
        "text": "The card, with the segment's title and summary, as one text for searching",
        "text_embedding": "That text as a vector, from the text model",
        "model": "The model that wrote the card",
        "prompt_version": "Which version of the instructions it was given",
    },
    METADATA_TABLE: {
        "key": "Such as the name of an embedding model setting",
        "value": "Its value",
    },
}


def describe_type(dtype: pa.DataType) -> str:
    """A short readable name for a column type, such as `list of {t_s, score}`."""
    if pa.types.is_fixed_size_list(dtype):
        return f"vector of {dtype.list_size}"
    if pa.types.is_list(dtype):
        return f"list of {describe_type(dtype.value_type)}"
    if isinstance(dtype, pa.BaseExtensionType) or pa.types.is_large_binary(dtype):
        return "blob"
    if pa.types.is_struct(dtype):
        names = [dtype.field(i).name for i in range(dtype.num_fields)]
        # Lance reads a blob column as a descriptor of where its bytes are.
        return "blob" if {"position", "size"} <= set(names) else f"{{{', '.join(names)}}}"
    return str(dtype)
