# Architecture

## Data flow

```mermaid
flowchart TD
    subgraph ingest["Ingest — CLI or UI Ingest tab"]
        direction TB
        W[discovery.walk] --> P["probe.get_meta<br/>ffprobe → VideoMeta"]
        P --> T["transcribe<br/>faster-whisper → Transcript"]
        T --> S{"segment_by"}
        S -->|semantic| SS["shots + semantic_segmenter<br/>Qwen 4 picks the cuts and titles"]
        S -->|fixed| SF["segmenter.compute_segments<br/>overlapping start–end windows"]
        SS --> MM["mindmap.build_mind_map<br/>Qwen 4 groups parts into themes"]
        SS --> C["clipper.extract_clip_bytes<br/>precise ffmpeg → mp4 bytes"]
        SF --> C
        C --> F["frames.extract_keyframe<br/>accurate ffmpeg → jpeg + PIL"]
        F --> ET["embed_text<br/>e5-instruct → 1024-d, L2-normalized"]
        ET --> EV["embed_vision<br/>SigLIP 2 → 1152-d, L2-normalized"]
        EV --> UP["WriteStage<br/>store.upsert_*"]
        MM --> UP
        UP --> IDX["search.ensure_indexes<br/>FTS + IVF, idempotent"]
    end

    IDX --> DB[("LanceDB<br/>videos · segments · frames · timelines<br/>mind_maps · scene_cards · _metadata")]

    subgraph analyze["Analyze — CLI analyze or UI Database tab"]
        direction TB
        FW["scene_cards.find_work<br/>segments without a card"] --> MC["scene_cards.make_cards<br/>frames + speech → Qwen 4 → card → e5"]
        MC --> IC["scene_cards.index_cards"]
    end

    DB --> FW
    IC -->|scene_cards| DB

    subgraph query["Search — CLI search or UI Search tab"]
        direction TB
        QQ[query] --> ENC[encode] --> SR["LanceDB vector / FTS over speech, cards and frames<br/>→ RRF fuse → hits"]
        SR --> HIT["hit → store.read_segment_blob clip_bytes → play"]
    end

    DB --> SR
```

## Module map

Every module lives under `src/lance_video/`. They form a rough dependency
gradient from pure/leaf modules up to the orchestration and front ends.

| Layer | Module | Responsibility |
|---|---|---|
| Config & models | `config.py` | Pydantic `SegmentationConfig`, `FrameSamplingConfig`, `Config` (validation lives here). |
| | `models.py` | `TranscriptWord`, `Transcript`, `VideoMeta` value objects. |
| | `schema.py` | PyArrow schemas, embedding-dim constants, Blob column metadata tags, table names. |
| Leaf helpers (pure / thin I/O) | `device.py` | `autodetect_device` / `resolve_device` (`auto`→`cuda`/`mps`/`cpu`). |
| | `discovery.py` | Recursive dir walk with include/exclude globs. |
| | `segmenter.py` | `compute_segments` — pure, no I/O; windowing + sentence snapping. |
| ffmpeg wrappers | `probe.py` | `ffprobe` → `VideoMeta`. |
| | `clipper.py` | `ffmpeg` clip extraction → MP4 bytes (frame-accurate seek). |
| | `frames.py` | `ffmpeg` single-frame extraction → `(jpeg_bytes, PIL.Image)` (accurate seek). |
| Models (lazy, process-cached) | `transcribe.py` | faster-whisper wrapper + `map_text_to_window`. |
| | `embed_text.py` | e5-instruct wrapper (asymmetric query/passage prompting). |
| | `embed_vision.py` | SigLIP 2 wrapper (shared text/image space, cross-modal). |
| Storage | `store.py` | LanceDB connect / upsert / blob reads / metadata / embedding-model guard. |
| Orchestration | `stages.py` | `Stage` protocol + eight concrete stages + `PipelineContext`. |
| | `pipeline.py` | `process_video` / `process_directory`. |
| Local model | `vlm.py` | HTTP client for `llama-server` / `mlx_vlm.server`. |
| | `vlm_server.py` | Starts `llama-server` when none is running. |
| | `semantic_segmenter.py` | Chooses where to cut. |
| | `mindmap.py` | Groups the parts of a video into themes and draws them. |
| | `scene_cards.py` | Describes what each segment shows. |
| Retrieval | `search.py` | `search_text` / `search_visual` / `search_multi`, RRF, `ensure_indexes`, `db_info`. |
| Front ends | `cli.py` | Typer app: `ingest` / `search` / `info` / `reindex` / `mindmap` / `analyze` / `ui`. |
| | `ui_app.py` | Gradio Blocks app + testable `run_search` / `play_clip`. |

## Data model

Seven tables, defined in `schema.py` and opened/created idempotently by
`store.ensure_tables`.

### `videos` — one row per ingested file
`video_id` (PK), `source_path`, `relative_path`, `duration_s`, `fps`,
`width`, `height`, `codec`, `size_bytes`, `ingested_at`, `segment_seconds`,
`overlap_seconds`, `transcript_full`.

`segment_seconds` / `overlap_seconds` are stored so a re-ingest can detect
whether the segmentation config changed (see [pipeline.md](pipeline.md#idempotency)).

### `segments` — one row per time window
`segment_id` (PK), `video_id` (FK), `idx`, `start_s`, `end_s`, `keyframe_t_s`,
`text`, `text_embedding` (fixed-size list, 1024), `visual_embedding`
(fixed-size list, 1152), `clip_bytes` (**Blob V2/V1**), `keyframe_jpeg`
(**Blob V2/V1**).

### `frames` — one row per extra sampled frame
Filled only when ingesting with `frames_per_segment > 1`; the main keyframe stays
on `segments`. `segment_id` (FK), `video_id` (FK), `idx`, `start_s`, `end_s`,
`keyframe_t_s` (this frame's time), `text`, `frames_per_segment` (the setting used,
so changing it triggers a re-ingest), `visual_embedding` (1152), `keyframe_jpeg`
(**Blob V2/V1**).

### `timelines` — one row per ingested file
`video_id`, `segment_strategy`, `words` (each word with start and end times),
`shots` (each picture change with its time and score), and `topics` (a title and
summary per segment, empty for fixed segments).

### `mind_maps` — one row per video with a mind map
`video_id`, `summary` of the whole video, and `themes` (title, summary, and the `idx`
of each segment about it). Every segment is in exactly one theme.

### `scene_cards` — one row per analyzed segment
Filled by `lance-video analyze`, not by ingest. `segment_id` (FK), `video_id` (FK), `idx`,
`description`, `kind`, `place`, `setting`, `time_of_day`, `mood`, lists of `people`,
`actions`, `objects`, `topics` and `screen_text`, then `text` (the card with the
segment's title and summary, for searching), `text_embedding` (1024), and the `model`
and `prompt_version` that made it. Cards from an older `prompt_version` are redone by the
next `analyze`. Re-ingesting or deleting a video removes its cards.

### `_metadata` — free-form key/value
Currently persists the two embedding-model identifiers the store was built with
(`text_embed_model`, `vision_embed_model`). This is what `info` reports and what
the [embedding-model guard](pipeline.md#embedding-model-guard) checks on
re-ingest.

### Identifiers
- `video_id = sha256(abspath)[:16]` — stable per absolute path. Moving the file
  invalidates the ID (a content-hash scheme is a known future upgrade).
- `segment_id = f"{video_id}:{idx:06d}"`.

## Blob storage (Blob V2 / legacy Blob V1)

`clip_bytes` and `keyframe_jpeg` are `pa.large_binary()` fields tagged with
`{"lance-encoding:blob": "true"}` (`schema._BLOB_METADATA`). Lance stores the
payload **out-of-line**; the column holds descriptors, not raw bytes, so large
binaries don't bloat columnar scans.

- On `lancedb` 0.42+ (Lance file format 2.2+), `create_table` automatically
  promotes these columns to adaptive **Blob V2**
  (`extension<lance.blob.v2<BlobType>>`).
- On older format 2.1 stores they remain **Blob V1**; keeping the metadata tag
  preserves backward compatibility.

Consequence: a normal read returns descriptors, **not** the bytes. To get bytes
back, `store.read_segment_blob(tables, segment_id, column)` resolves the segment
to its Lance `_rowid`, then calls `Dataset.take_blobs(column, ids=[rowid])`
(which works for both V1 and V2). The UI uses this to materialize a clip to a
tempfile for the `<video>` element. `BLOB_COLUMNS` in `store.py` is the
allow-list of blob columns.

## Models and devices

Three model families, all loaded **lazily** (imports of `lance_video` do not
drag in torch) and **process-cached** by a `(model_name, device)` (or
`(model_name, device, compute_type)`) key:

| Wrapper | Default checkpoint | Output | Loader |
|---|---|---|---|
| `WhisperTranscriber` | `small.en` (faster-whisper) | word-timestamped transcript | `get_transcriber` |
| `E5Embedder` | `intfloat/multilingual-e5-large-instruct` | 1024-d, L2-normalized | `get_text_embedder` |
| `SigLIPEmbedder` | `google/siglip2-so400m-patch14-384` | 1152-d, L2-normalized | `get_vision_embedder` |

- **e5 is asymmetric**: passages are encoded as-is; queries are wrapped as
  `Instruct: {task}\nQuery: {query}`. Vectors are L2-normalized so cosine
  similarity equals the dot product.
- **SigLIP 2 shares an embedding space** across its text and image towers, so a
  text query (`encode_text`) can be compared directly against stored image
  vectors (`encode_image`). This is what powers `visual` and `multi` search.
- Embedding dimensions are single-sourced in `schema.py` (`TEXT_EMBED_DIM`,
  `VISION_EMBED_DIM`) and re-exported by the embedder modules; `SegmentRow`
  validates them in `__post_init__`.
- **Device**: `resolve_device("auto")` prefers `cuda`, then `mps`, then `cpu`.
  `cuda`/`mps`/`cpu` pass through; anything else raises. Whisper runs on
  CTranslate2, not torch, so `transcribe._resolve_backend` makes the same choice
  from what CTranslate2 supports, uses float16 where available (float32 on CPU),
  and falls back to CPU if its experimental MPS backend fails to load.
- **SigLIP queries are lowercased** before encoding: the model expects lowercase
  text and its tokenizer is case-sensitive.

## Config surface

`Config` (in `config.py`) is built directly from CLI flags / UI widgets — it is
not read from a file. Notable validation:

- `SegmentationConfig`: `segment_seconds > 0`, `overlap_seconds >= 0`, and a
  model-level check that `segment_seconds - overlap_seconds > 0` (the step must
  be positive or windowing would never advance).
- `FrameSamplingConfig`: `position` is clamped to `[0, 1]`; `jpeg_quality` in
  `[1, 100]`; `max_long_edge > 0`.
- `Config` also carries the model identifiers, `device`, `db_path`, include /
  exclude globs, and `workers`.
