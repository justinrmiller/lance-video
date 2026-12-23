# The ingest pipeline

Ingest is a linear chain of **stages** run per video. `pipeline.process_video`
builds a fresh `PipelineContext`, then walks `DEFAULT_STAGES` in order; each
stage mutates the context in place. `pipeline.process_directory` discovers files
under a root, runs `process_video` on each, and (by default) builds the search
indexes once at the end.

```mermaid
flowchart LR
    P[ProbeStage] --> T[TranscribeStage] --> S[SegmentStage] --> C[ClipStage]
    C --> F[FrameStage] --> ET[EmbedTextStage] --> EV[EmbedVisionStage] --> W[WriteStage]
    P -. "skipped / not ready<br/>short-circuits the rest" .-> X((end))
```

## The stage protocol

A `Stage` (see `stages.py`) is any object with:

```python
name: str


def is_ready(self, ctx: PipelineContext) -> bool: ...
def run(self, ctx: PipelineContext) -> StageResult: ...
```

The driver loop is deliberately simple:

```python
for stage in chain:
    if not stage.is_ready(ctx):
        break  # first not-ready stage ends the run for this video
    stage.run(ctx)
```

`is_ready` returning `False` short-circuits the rest of the chain. The most
common reason is the idempotency skip (below): `ProbeStage` sets `ctx.skipped`,
and every downstream stage's `is_ready` checks `not ctx.skipped`. Any exception
in a stage is caught per-video by `process_video` and reported as a failed
`ProcessResult` — one bad file doesn't abort the batch.

## The eight stages

| # | Stage | What it does | Writes to context |
|---|---|---|---|
| 1 | `ProbeStage` | `ffprobe` the file; run the idempotency check. | `ctx.meta`, maybe `ctx.skipped` |
| 2 | `TranscribeStage` | Decode to 16 kHz mono (falling back to the louder channel wherever a stereo mix would cancel out), then faster-whisper with word timestamps. | `ctx.transcript` |
| 3 | `SegmentStage` | `semantic_parts` (default) or `compute_segments` → windows; map transcript text into each window; pick each frame time (`frames_per_segment`). | `ctx.segments` |
| 4 | `ClipStage` | Extract a **precise** MP4 clip per segment. | `s.clip_bytes` |
| 5 | `FrameStage` | Extract the keyframe JPEG + PIL image per segment, plus any extra frames. | `s.keyframe_jpeg`, `s.frame_image` |
| 6 | `EmbedTextStage` | e5 `encode_passages` over segment texts. | `s.text_embedding` |
| 7 | `EmbedVisionStage` | SigLIP `encode_images` over every sampled frame. | `s.visual_embedding` |
| 8 | `WriteStage` | Build `SegmentRow`s + `VideoRow` and upsert segments before the video row. | LanceDB |

The embed stages assert the returned vector count matches the segment count,
`SegmentStage` rejects zero-duration videos that produce no segments, and
`WriteStage` only fires once every segment has a clip, a keyframe, and both
embeddings. It removes any earlier version of the video first, then writes extra
frames, segments, and finally the `videos` row, so a failure partway never leaves
an entry that would cause future ingests to skip the file.

## Idempotency

`ProbeStage` computes `video_id_for_path` and looks for an existing `videos`
row. If one exists **and** its `segment_seconds` / `overlap_seconds` match the
current config (`math.isclose(..., rel_tol=1e-5, abs_tol=1e-5)` to absorb
`float32` round-trip error) **and** it was sampled with the same
`frames_per_segment` and `segment_by` strategy, the video is marked `skipped` and downstream stages no-op.
If any of those differ, the video is processed again and its old rows replaced.
`--force` bypasses the skip entirely.

Nothing else is compared: replacing a file under the same path, or changing the
Whisper model, `describe_pictures`, tail merging, sentence snapping or the other frame options needs
`--force`.

## Segmentation

### Semantic (default)

Cuts fall where the meaning changes, and length plays no role: a part can last
fifteen seconds or ten minutes.

1. `shots.detect_shot_changes` decodes the video once at 5 frames per second and
   finds changes that stand out from their surroundings, so slides next to a
   static camera are found and steady motion is not.
2. With `describe_pictures`, the model describes one frame of every shot.
3. `semantic_segmenter.find_moments` lists the video as numbered moments: each
   sentence, and each shot where nobody speaks. Picture changes are noted.
4. `semantic_segmenter.semantic_parts` asks the model where a new subject, question
   or scene begins. The reply is JSON whose schema the server enforces, and it can
   only name existing moments, so cuts never split a sentence and no timestamp can
   be made up. Long videos take several requests; each restarts from the last part
   of the one before, so the joins don't cause cuts.

Each segment gets a title and a one-sentence summary, stored in `timelines` with
the word timings and shot changes. Search results show the title. One more request
groups the parts into themes for the mind map (`mind_maps`); if it fails, ingest
carries on and the map can be built later.

Segments can be long, so two later stages adapt: `frame` adds a frame for each shot
within the segment (12 frames at most), and `embed_text` embeds long text, led by
the title and summary, in pieces and averages them.

The model runs in a local server, started on demand (see
[contextual-analysis.md](contextual-analysis.md)). `probe` makes sure it is up, so a
missing model fails before any slow work.

### Fixed

`segmenter.compute_segments(duration_s, cfg, transcript)` is pure. It produces
overlapping `[start, end)` windows with `step = segment_seconds - overlap_seconds`,
then optionally:

- **Merges a short tail** (`merge_short_tail`, `min_tail_seconds`): if the final
  window is shorter than `min_tail_seconds`, it's folded into the previous one.
- **Snaps to sentences** (`sentence_snap_tolerance_seconds > 0`): window
  boundaries move to the nearest sentence-ending word within tolerance, using
  the transcript's `is_sentence_end` words.

`transcribe.map_text_to_window(transcript, start, end)` assigns each window its
text: a word belongs to the window if `[w.start, w.end)` overlaps `[start, end)`.
Because windows overlap, adjacent segments can share boundary words — expected.

## Accurate clip and frame extraction

Both `clipper` and `frames` seek **frame-accurately** so a stored clip/keyframe
lines up with the exact `[start, end)` window (and therefore with the transcript
text mapped to that window).

- **Naive fast seek** (`-ss` before `-i` with `-c copy`) snaps to the nearest
  keyframe *before* the timestamp — on long-GOP video that can be seconds early,
  which is what causes "the audio doesn't match the caption."
- **The fix** (`_accurate_seek_args` in `clipper.py`, `_seek_args` in
  `frames.py`): for small offsets, output-seek from the start (`-i PATH -ss t`),
  which is exact; for large offsets, do a coarse input seek to
  `t - WINDOW` then a fine output seek of the remainder — accurate *and* fast.
- `ClipStage` calls `extract_clip_bytes(..., precise=True)`, so clips are
  re-encoded (libx264 `veryfast` / aac) with the accurate seek rather than
  stream-copied. Stream copy remains available (`precise=False`) for callers who
  want speed and can tolerate keyframe-snapped starts.

> Because the clip encoding changed, clips ingested by older versions are still
> keyframe-snapped. Re-ingest with `--force` to regenerate them.

## Embedding-model guard

Embedding columns are fixed-dimension, so writing vectors from a *different*
model that happens to share the dimension would silently corrupt search. To
prevent that, both ingest paths call
`store.assert_or_set_embedding_models(tables, text_embed_model=..., vision_embed_model=..., force=...)`:

- On a fresh store, it records the identifiers in `_metadata`.
- On a populated store, it raises `store.EmbeddingModelMismatch` if either
  requested model differs from the stored one — unless `force=True`, which
  overwrites the identifiers (the caller is then responsible for a full
  `--force` re-ingest so every segment is re-embedded consistently).

The CLI surfaces the mismatch as a non-zero exit; the UI Ingest tab yields an
`ingest aborted: …` log line and stops.

## Auto-indexing

After a batch with at least one successful write, `process_directory` calls
`search.ensure_indexes(replace=False)` so the first `text`-mode query doesn't hit
"no INVERTED index" and vector search is accelerated once the table is large
enough. It's idempotent — existing indexes are reported as `exists`. See
[search.md](search.md#indexing) for the details.
