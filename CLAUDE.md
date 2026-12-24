# CLAUDE.md

Guidance for Claude Code (and other agents) working in this repository.

## What this is

`lance-video` indexes a directory of videos into a **LanceDB** store with
multi-modal embeddings and searches it from a CLI or a Gradio web app. Ingest
splits each video into **segments** where the subject or scene changes, as judged by a local LLM, and stores, per segment: the
transcript text, a text embedding (e5-instruct, 1024-d), a keyframe's visual
embedding (SigLIP 2, 1152-d), the keyframe JPEG, and a short MP4 clip.

Deep-dive docs live in [`docs/`](docs/README.md): `architecture.md`,
`pipeline.md`, `search.md`, `cli-and-ui.md`, `development.md`.

## Commands

```bash
uv sync --all-groups                 # install runtime + dev deps
uv run pytest                        # tests (473 passed, 6 skipped)
uv run ruff check src tests          # lint
uv run ruff format --check src tests scripts
uv run ty check                      # static types (Astral's `ty`, not mypy)
LV_INTEGRATION=1 uv run pytest tests/test_integration_real_models.py   # opt-in, downloads ~6GB

uv run lance-video ingest ./videos --db-path ./lance-video.db
uv run lance-video search "..." --mode text|visual|multi
uv run lance-video info | reindex | mindmap | analyze
uv run lance-video ui                # Gradio at http://127.0.0.1:7860
```

Run the full gate (`pytest` + `ruff check` + `ruff format --check` + `ty check`)
before considering a change done.

## Requirements

- **Python 3.14+**, **ffmpeg + ffprobe** on `PATH`, **uv** for env management.
- Optional GPU (CUDA/MPS) — auto-detected, falls back to CPU.

## Architecture at a glance

Source is `src/lance_video/`. Rough layering (leaf → orchestration → front ends):

- **Pure / config**: `config.py`, `models.py`, `schema.py`, `device.py`,
  `discovery.py`, `segmenter.py` (fixed windows).
- **ffmpeg wrappers**: `probe.py`, `clipper.py`, `frames.py`, `shots.py`.
- **Local vision-language model**: `vlm.py`, an HTTP client for `llama-server` or
  `mlx_vlm.server`; `vlm_server.py` starts `llama-server` when none is running. `semantic_segmenter.py` uses it to choose cuts and `mindmap.py` to
  group the resulting parts into themes (and to draw the map).
- **Models (lazy, process-cached)**: `transcribe.py`, `embed_text.py`,
  `embed_vision.py`.
- **Storage**: `store.py` (LanceDB, seven tables: `videos` / `segments` / `frames` / `timelines` / `mind_maps` /
  `scene_cards` /
  `_metadata`).
- **Orchestration**: `stages.py` (8-stage `Stage` protocol), `pipeline.py`.
- **Retrieval**: `search.py`. **Front ends**: `cli.py` (Typer), `ui_app.py`
  (Gradio).

Pipeline stages, in order: Probe → Transcribe → Segment → Clip → Frame →
EmbedText → EmbedVision → Write. Each mutates a `PipelineContext`; the first
`is_ready() == False` stage ends the run for that video.

## Conventions

- `from __future__ import annotations` in every module; fully typed (`ty` gates).
- Ruff: `E,F,I,UP,B,SIM`, line length 100, target `py314`. `cli.py` is exempt
  from `B008` (Typer `Option(...)` defaults).
- Tests use a deterministic 10s fixture video (`conftest.py` `fixture_video`) and
  hash-based model fakes (`tests/_fakes.py`) — no real weights during `pytest`.
  Model loaders expose `_reset_cache_for_tests()`.
- Prefer editing in the style of the surrounding module (thin ffmpeg wrappers,
  small pure helpers, dataclasses for rows/results).

## Gotchas / non-obvious invariants

- **Blob columns** (`clip_bytes`, `keyframe_jpeg`) are promoted to **Blob V2**
  (`lance.blob.v2`) on new format `2.2+` stores created with `lancedb` 0.42+;
  legacy format `2.1` stores remain Blob V1. Normal reads return descriptors,
  not bytes — always read them via `store.read_segment_blob`.
- **Mono downmix**: don't use ffmpeg `-ac 1` on multi-channel audio for Whisper;
  recordings with one channel inverted cancel to silence and transcribe as
  "Thank you." `transcribe._downmix_stereo` handles this per second of audio.
- **Semantic segments** (the default) need a model server, started on demand by
  `LocalVLM.check()`; `--segment-by fixed` doesn't. Tests must never start the real one
  (`conftest.py` blocks it). The model picks from numbered moments, never timestamps; keep it
  that way. Length must not influence the cuts. `timelines.topics` is aligned with
  segment `idx`.
- **Text embeddings** stop at 512 tokens, so use `E5Embedder.encode_documents`, which
  averages pieces, for anything that can be long.
- **Scene cards** (`scene_cards.py`, `lance-video analyze`): don't show the model the
  segment's title or summary, whose mistakes it repeats, and list every allowed value in the
  prompt; the schema alone forces it into wrong ones. Raise `PROMPT_VERSION` when either changes.
  Search ranks a segment by the better of its speech and its card, never the sum
  (`_meaning_search` / `_word_search`). Partly analyzed stores still favor segments with cards.
- **Shot scores**: ffmpeg's `scene` compares only brightness on YUV input, so
  `shots.py` converts to RGB first. It samples 5 fps because slide fades are
  invisible at full rate.
- **Whisper device**: CTranslate2's own `auto` never picks MPS, so
  `transcribe._resolve_backend` does, along with an explicit compute type.
- **Multiple frames**: with `frames_per_segment > 1` the main keyframe stays on
  `segments` and the rest go to `frames`. Visual search must go through
  `search._visual_search`, which ranks segments by their best frame. Columns the
  two tables share must keep the same names, since one SQL filter runs on both.
- **SigLIP queries are lowercased** in `encode_text`; its tokenizer is
  case-sensitive and capitals wreck the ranking.
- **Write order**: `WriteStage` deletes the old video first and writes the
  `videos` row last, so an interrupted re-ingest is redone, not skipped.
- **Embedding-model guard**: ingest calls `store.assert_or_set_embedding_models`.
  Switching to a different model (even same dimension) against a populated store
  raises `EmbeddingModelMismatch` unless `--force`. Embedding dims are
  single-sourced in `schema.py` (`TEXT_EMBED_DIM` / `VISION_EMBED_DIM`).
- **Accurate seeking**: clips (`ClipStage`, `precise=True`) and keyframes are
  extracted with frame-accurate ffmpeg seeking so content aligns with the
  segment's `[start, end)` window. Don't reintroduce `-ss` before `-i` with
  `-c copy` for aligned output. Clips from older ingests are keyframe-snapped;
  fix with `--force` re-ingest.
- **Search scores**: hybrid (`text`) and `multi` fuse with RRF, then normalize to
  `(0, 1]` (`_normalize_fused_scores`) so scores are comparable to the cosine
  `visual` path. Raw per-source contributions stay in `SearchHit.components`.
- **`ensure_indexes`** decides status from `list_indices()` + `count_rows()`, not
  exception text; vector indexes are skipped below 256 rows (IVF training floor).
- **Gradio import** is at module top in `ui_app.py` (its introspection needs
  `gr.SelectData` resolvable); `cli.py` lazy-imports `ui_app.launch`, so the CLI
  doesn't pay the gradio import unless you launch the UI.
- The Search tab renders results as a **`gr.Dataframe` table** (not a gallery)
  below the video player; `run_search` returns `(table_rows, raw_hits)` and a
  row click plays that segment's clip. The UI has five tabs: Ingest, Search, Mind map,
  Database (auto-refreshes on tab select), and Guide (`guide_markdown()`).

## Housekeeping

- Only commit/push when asked; branch off `main` first if needed.
- ffmpeg is required for most tests — they'll error clearly if it's missing.
