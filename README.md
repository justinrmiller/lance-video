# lance-video

A Python pipeline that indexes a directory of videos into a LanceDB store with multi-modal embeddings, plus a Gradio web UI and CLI for searching it. A local model splits each video where the subject changes, maps out its themes and, if you ask, describes what every part shows.

[Project site](https://www.justinrmiller.com/lance-video/) · [Documentation](docs/README.md) · [Architecture](docs/architecture.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/screenshots/search-dark.png">
  <img src="docs/screenshots/search-light.png" alt="The Search tab: a search for guests arriving in funeral cars finds the hearse scene in House on Haunted Hill, with the clip, its scene card and the ranked results.">
</picture>

```mermaid
flowchart TD
    subgraph ingest["uv run lance-video ingest ./videos"]
        direction TB
        A["ffprobe<br/>length, size, format"] --> B["ffmpeg + faster-whisper<br/>transcript with word times"]
        B --> C["split into segments<br/>semantic: Qwen 4 reads the speech and looks at the shots<br/>fixed: equal lengths"]
        C --> D["ffmpeg<br/>clip + keyframes"]
        C -->|semantic| M["Qwen 4<br/>mind map: summary + themes"]
        D --> E["e5-instruct<br/>speech embedding (1024-d)"]
        D --> F["SigLIP 2<br/>frame embeddings (1152-d)"]
    end

    E --> DB
    F --> DB
    M --> DB
    DB[("./lance-video.db<br/>videos · segments · frames · timelines · mind_maps · scene_cards · _metadata<br/>Blob V2/V1: clip_bytes + keyframe_jpeg<br/>local dir or s3://…")]

    subgraph analyze["uv run lance-video analyze (optional)"]
        direction TB
        S1["each segment's frames + speech"] --> S2["Qwen 4<br/>scene card: description, people, place, mood…"]
        S2 --> S3["e5-instruct<br/>card embedding (1024-d)"]
    end

    DB --> S1
    S3 -->|scene_cards| DB

    subgraph search["uv run lance-video ui / search"]
        direction TB
        Q1["text query: text / multi"] --> EN1["e5 encode_query"]
        Q2["text query: visual / multi"] --> EN2["SigLIP encode_text"]
        Q3["image: visual"] --> EN3["SigLIP encode_image"]
        EN1 --> RT["speech + scene cards<br/>vector + full-text, best match per segment"]
        EN2 --> RV["frames<br/>vector, best frame per segment"]
        EN3 --> RV
        FL["filters<br/>SQL, or kind / mood / setting / time / place"] -.-> RT
        FL -.-> RV
        RT --> RANK["RRF fusion + score normalize"]
        RV --> RANK
        RANK --> TBL["results table<br/>score · title · time · text · video"]
        TBL --> PLAY["click a row<br/>clip plays, scene card shows"]
    end

    DB --> RT
    DB --> RV
```

## Highlights

- **Ingest pipeline**: Walks a folder or single file using case-insensitive globs (`.mp4`, `.mkv`, `.mov`, `.webm`). Probes stream metadata (skipping embedded `attached_pic` cover-art streams), decodes audio via `ffmpeg` aligned to video `t=0` and transcribes with `faster-whisper` (silent videos index cleanly with empty transcripts), splits where a local model finds the subject or scene changing (or into configurable overlapping windows with short-tail merging and optional sentence-boundary snapping), extracts frame-accurate browser-playable H.264 `yuv420p` / AAC clips and JPEG keyframes, and computes L2-normalized **e5-instruct** (1024-d) and batched **SigLIP 2** (1152-d) embeddings.
- **Understanding, on your own machine**: Qwen 4, run through `llama.cpp` or mlx-vlm, chooses the cuts, titles and summarizes each segment, groups them into a **mind map**, and makes **scene cards** describing what each one shows. Nothing is sent to a hosted service.
- **Storage**: LanceDB store with seven tables (`videos`, `segments`, `frames`, `timelines`, `mind_maps`, `scene_cards`, `_metadata`), out-of-line Blob V2/V1 media columns (`clip_bytes`, `keyframe_jpeg`), idempotent re-runs (`float32`-tolerant config check, segments-before-video writes so segment failures do not leave orphan skip records, and an embedding-model mismatch guard). All commands accept either a local directory or a remote URI (`s3://`, `gs://`, etc.).
- **Search**: Three modes over the same store — `text` (hybrid e5 vector + BM25 FTS via RRF), `visual` (SigLIP 2 text-to-frame or image-to-frame), and `multi` (weighted RRF blend of both). `text` and `multi` also match the scene cards made by `analyze`, which can filter any mode by kind, mood, place, setting or time of day — plus LanceDB SQL `WHERE` pre-filters and percent-encoded `file://…#t=start,end` deep links.
- **Interfaces & tooling**: Typer CLI (`ingest`, `search`, `mindmap`, `analyze`, `info`, `reindex`, `ui`), Gradio 6 web UI with a calm neutral dark/light theme and five tabs (**Ingest**, **Search**, **Mind map**, **Database**, **Guide**), `Makefile` task shortcuts, GitHub Actions CI (`ruff` + `ty` + `pytest` with a `>= 90%` branch-coverage gate), and a static landing site deployed via GitHub Pages.

## Documentation

Detailed reference docs live in [`docs/`](docs/README.md):

- [architecture.md](docs/architecture.md) — module map, data model, Blob V2/V1 storage, models/devices, config.
- [pipeline.md](docs/pipeline.md) — the eight ingest stages, idempotency, accurate clip/frame seeking, the embedding-model guard.
- [search.md](docs/search.md) — the three modes, RRF fusion, score normalization, indexing.
- [cli-and-ui.md](docs/cli-and-ui.md) — full CLI flag reference and the Gradio tabs.
- [contextual-analysis.md](docs/contextual-analysis.md) — the local model: how it is run, semantic cuts, and what could come next.
- [development.md](docs/development.md) — tests, tooling, conventions, extending the pipeline.

[`docs/screenshots/`](docs/screenshots/) holds the dark/light Gradio captures used here and on the landing site, [`lance-video-landing-site/`](lance-video-landing-site/) contains the static site and asset generator, and [`CLAUDE.md`](CLAUDE.md) is a condensed agent-oriented guide to the project.

## Requirements

| What | Needed for | Install |
|---|---|---|
| **[uv](https://docs.astral.sh/uv/)** | Python and all Python packages | `brew install uv`, or see [its install guide](https://docs.astral.sh/uv/getting-started/installation/) |
| **Python 3.14** | everything (3.15 is not supported yet, because `onnxruntime` publishes wheels through 3.14) | `uv sync` fetches it if you don't have it |
| **ffmpeg + ffprobe** on `PATH` | reading videos, cutting clips and frames | `brew install ffmpeg` (macOS) or `sudo apt install ffmpeg` (Debian/Ubuntu) |
| **[llama.cpp](https://github.com/ggml-org/llama.cpp)** (`llama-server` on `PATH`) | `semantic` cuts (the default), mind maps and scene cards | `brew install llama.cpp`, or a [release build](https://github.com/ggml-org/llama.cpp/releases) |
| **A Qwen 4 model** in GGUF format | the same | [see below](#local-model) |

The last two are optional: without them, ingest with `--segment-by fixed`, and skip mind maps and scene cards. Search never needs them.

A GPU is optional too. CUDA and Apple Silicon (MPS) are detected automatically for the embeddings and Whisper, with the CPU as the fallback.

### Local model

`lance-video` never downloads this model itself. This gets the one it was tested with, about 37 GB including the `mmproj` file that lets it see pictures:

```bash
uv run hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q4_K_XL/*" --include "mmproj-F16.gguf"
```

Run it after `uv sync`. The model takes about 26 GB of memory while in use; it was tested on a Mac with 48 GB.

There is nothing else to set up: `lance-video` finds the files in the Hugging Face cache and starts `llama-server` when it needs it. To use a GGUF kept elsewhere, set `LV_VLM_GGUF` to its path and keep its `mmproj` file in the same folder. To use mlx-vlm or a server you run yourself, see [docs/contextual-analysis.md](docs/contextual-analysis.md).

### Downloaded on first use

The first ingest downloads Whisper, e5-instruct and SigLIP 2 to `~/.cache/huggingface` (about 5–6 GB). No account or API key is needed.

## Quickstart

```bash
git clone https://github.com/justinrmiller/lance-video.git
cd lance-video
uv sync
uv run pytest -v     # 479 passed, 6 skipped
```

### Ingest

By default a local model cuts each video where its subject or scene changes and titles every part. It starts by itself once llama.cpp and the [local model](#local-model) are installed:

```bash
uv run lance-video ingest ./videos --db-path ./lance-video.db
```

Without a model, cut at equal lengths instead:

```bash
uv run lance-video ingest ./videos --segment-by fixed --segment-seconds 30
```

Videos already in the store are skipped; add `--force` to process them again. Silent videos are supported and indexed with empty transcripts; filename include/exclude globs are case-insensitive. Every command accepts either a local directory or a remote URI such as `s3://my-bucket/lance-video.db` for `--db-path`.

### Search from the CLI

```bash
uv run lance-video search "artificial intelligence" --mode text  --limit 5
uv run lance-video search "a person at a desk"      --mode visual --limit 5
uv run lance-video search --image ./query.jpg --mode visual
# For better visual recall, index several frames per segment at ingest time:
uv run lance-video ingest ./videos --frames-per-segment 4
uv run lance-video search "computer chronicles"     --mode multi  --visual-weight 0.4
uv run lance-video mindmap      # outline of each video: summary, themes, parts
uv run lance-video info
uv run lance-video reindex
```

### Scene cards

Search on its own matches what was said and what a frame looks like. A **scene card** adds a written description of what each segment shows: the place, people, actions, objects, topics, mood and any text on screen. The local model makes one from up to six frames and the segment's speech:

```bash
uv run lance-video analyze                # every video
uv run lance-video analyze movie1         # videos with "movie1" in their path
uv run lance-video analyze --rebuild      # replace the cards already made
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/screenshots/scene-cards-dark.png">
  <img src="docs/screenshots/scene-cards-light.png" alt="The Search tab with the Mood filter set to Frightening. A search for a skeleton in the cellar finds the scene in House on Haunted Hill, with its scene card under the clip.">
</picture>

`text` and `multi` searches then match cards as well as speech, and every mode can filter on them:

```bash
uv run lance-video search "a skeleton in the cellar"
uv run lance-video search "a woman alone" --mood frightening --place cellar
uv run lance-video search "two people talking" --mode visual --setting outdoors --time-of-day night
```

- It needs the [local model](#local-model) and videos that are already ingested. It never re-ingests them, so it works on an existing store.
- Allow 10 to 25 seconds per segment. A 75-minute film with 55 segments took about 13 minutes on an Apple Silicon Mac with 48 GB.
- Each card is saved as it is made. Stop at any time, and the next run continues with the segments that have none.
- Analyze every video in the store: search favors segments that have a card.

### Search from the web UI

```bash
uv run lance-video ui --db-path ./lance-video.db
# open http://127.0.0.1:7860
```

The UI is a Gradio 6 Blocks app styled with a restrained neutral dark/light theme (`build_theme()`) and five tabs:

**Ingest** — run the full pipeline from the browser.
- Point at a videos directory (or single file; defaults to `./videos`), set case-insensitive include / exclude globs, hit **Discover** to preview the file list.
- All `SegmentationConfig` (including `min_tail_seconds`) and `FrameSamplingConfig` knobs from the CLI, plus `--force`, are exposed as sliders / checkboxes. Only the options for the selected segmentation type are shown.
- **Run ingest** kicks off a streaming generator that updates a live progress bar and growing log as each stage starts and finishes. **Cancel** stops cleanly mid-run before writing the in-flight video while keeping already-finished videos indexed.
- The Whisper transcriber loads lazily on first run; the search embedders load at app start.

**Search**
- **Free-form text query** — no menu, no pre-computed vectors. Each query is encoded server-side on click.
- **Mode switcher** — `text` (e5 + FTS hybrid), `visual` (SigLIP 2 cross-modal), `multi` (RRF blend of both).
- **Image upload** — drop in any image; SigLIP 2 encodes it and searches against every sampled frame.
- **Scene card filters** — keep only segments whose card has a kind, mood, setting, time of day or place.
- **SQL filter** — pass a `WHERE` expression like `start_s >= 60` straight to LanceDB.
- **Results table** — a `gr.Dataframe` of hits (`# · score · title · time · text · video`), rendered below the video player.
- **Inline clip playback** — click a row; the segment's `clip_bytes` blob column is read out, written to a tempfile, and fed to the `<video>` player with autoplay. Its title, summary and scene card appear below.

**Mind map** — see what a whole video is about.
- A summary, then a map with the video in the middle, its main themes around it, and the parts about each theme outside them.
- Click a part to play its clip and read its summary, or a theme to read what the video says about it.
- Made automatically by `semantic` ingests; also `lance-video mindmap` in the terminal.

**Database** — administer the LanceDB store (auto-refreshes when you switch to the tab).
- Top: stats Markdown (row counts, persisted embedding model identifiers, the local model on this machine, every index on the segments table), updated automatically after rebuilds and deletes.
- **Schema** (collapsed accordion): every table, its columns and what they hold.
- Middle: videos dataframe, with how many of each video's segments have a scene card; click a row to load its segments, in order with titles and summaries, and its keyframe gallery.
- Clip viewer: click a keyframe or a segment row to play its stored clip next to the full keyframe.
- **Scene cards** (collapsed accordion): **Analyze** the selected video or every video, as `lance-video analyze` does, with progress and Cancel. A segment's card shows under the player here and in Search.
- **Rebuild indexes** button = `lance-video reindex` (drops + creates the FTS and IVF indexes on segments, frames and scene cards).
- Danger zone (collapsed accordion): delete the selected video + its segments, gated by an "I understand…" checkbox (clears selection and resets the checkbox afterward).

**Guide** — built-in reference explaining how the **Ingest**, **Search**, **Mind map**, **Database**, and **Guide** tabs work and what each control does.

## Repository layout

```
lance-video/
├── .github/workflows/
│   ├── ci.yml                     # ruff check/format, ty, pytest + >=90% branch coverage
│   └── pages.yml                  # publishes lance-video-landing-site/ to GitHub Pages
├── .pre-commit-config.yaml
├── CLAUDE.md                      # condensed agent-oriented project guide
├── Makefile                       # make check / lint / fmt / typecheck / cov / ui / help
├── pyproject.toml
├── uv.lock
├── docs/                          # architecture, pipeline, search, cli-and-ui, contextual-analysis, development
│   └── screenshots/               # dark/light Gradio captures (Ingest, Search, scene cards, Mind map, Database)
├── lance-video-landing-site/      # static landing site + make_assets.py
├── scripts/
│   ├── demo.sh                    # one-shot ingest + search demo (CLI only)
│   └── verify_blob.py             # verifies Blob V2/V1 column encoding and take_blobs reads
├── src/lance_video/
│   ├── cli.py                     # typer: ingest / search / mindmap / analyze / info / reindex / ui
│   ├── clipper.py                 # ffmpeg clip extraction -> browser-playable MP4 bytes
│   ├── config.py                  # SegmentationConfig, FrameSamplingConfig, Config
│   ├── device.py                  # autodetect_device / resolve_device
│   ├── discovery.py               # case-insensitive recursive walk with include/exclude globs
│   ├── embed_text.py              # e5-instruct (1024-d, L2-normalized)
│   ├── embed_vision.py            # SigLIP 2 (1152-d, batched, L2-normalized, cross-modal)
│   ├── frames.py                  # ffmpeg frame-accurate extraction -> (jpeg, PIL.Image)
│   ├── mindmap.py                 # groups a video's parts into themes, draws the map as SVG
│   ├── models.py                  # TranscriptWord, Transcript, VideoMeta
│   ├── pipeline.py                # process_video / process_directory
│   ├── probe.py                   # ffprobe wrapper -> VideoMeta (skips attached_pic)
│   ├── scene_cards.py             # what each segment shows, from the local model
│   ├── schema.py                  # PyArrow schemas + dim constants + blob tags (Blob V2/V1)
│   ├── search.py                  # text / visual / multi + ensure_indexes + db_info
│   ├── segmenter.py               # compute_segments — pure, no I/O
│   ├── semantic_segmenter.py      # cuts where the subject or scene changes, with the local model
│   ├── shots.py                   # ffmpeg shot-change detection
│   ├── stages.py                  # Stage protocol + 8 concrete stages
│   ├── store.py                   # LanceDB connect / URI helpers / upsert / blob reads
│   ├── transcribe.py              # ffmpeg audio decode + faster-whisper + map_text_to_window
│   ├── ui_app.py                  # Gradio 6 Blocks app, neutral theme, Guide tab, pure helpers
│   ├── vlm.py                     # HTTP client for llama-server / mlx_vlm.server
│   └── vlm_server.py              # finds the model and starts llama-server when needed
└── tests/                         # 479 tests (+ 6 opt-in integration tests)
    ├── _fakes.py                  # shared fake Whisper / e5 / SigLIP 2
    ├── conftest.py                # session-scoped fixture_video
    └── fixtures/make_fixture.py   # deterministic 10s color-bar + sine-wave video
```

## How the UI actually works

The UI logic lives in plain, unit-tested Python functions in `src/lance_video/ui_app.py` (`tests/test_ui_app.py`), with Gradio acting as the I/O layer:

- `run_search(ctx, query, mode, image, limit, sql_filter, visual_weight, card_filter)` and `play_clip(ctx, raw_hits, selected_index)` drive the **Search** tab — submit returns `(table_rows, raw_hits)` stashed in `gr.State`, and selecting a row extracts `clip_bytes` to a tempfile for the `gr.Video` player.
- `discover_for_table` and `run_ingest_streaming` drive the **Ingest** tab's preview table and progress/log stream.
- `run_analyze_streaming` makes scene cards with progress and Cancel, and `card_markdown` shows one under the player.
- `list_videos`, `list_segments_for_video`, `keyframe_gallery`, `segment_media`, `selected_video_id_from_table`, `db_stats_markdown`, `delete_video_action`, and `rebuild_indexes_action` drive the **Database** tab.
- `guide_markdown` supplies the **Guide** tab content, and `build_theme` builds the neutral dark/light Gradio theme.

The Gradio import is at module top because Gradio's introspection calls `typing.get_type_hints()` on event handlers, and `gr.SelectData` annotations can't be resolved if `gr` is only bound inside a function. Once is enough; the CLI lazy-imports `ui_app.launch`, so the gradio import only fires when you actually launch the UI (or run the UI tests).

## Testing

```bash
uv run pytest -v                                                              # 479 passed, 6 skipped
uv run ruff check src tests scripts lance-video-landing-site/make_assets.py   # lint
uv run ruff format --check src tests scripts lance-video-landing-site/make_assets.py  # formatting gate
uv run ty check                                                               # static type check (Astral's `ty`)

# Coverage (branch + missing lines; baseline ~96.7%, CI enforces >= 90%).
LV_INTEGRATION=0 uv run pytest --cov --cov-report=term-missing --cov-fail-under=90
uv run pytest --cov --cov-report=html       # writes htmlcov/index.html

# Opt-in: hits the real model weights (~6 GB downloads on first run).
LV_INTEGRATION=1 uv run pytest tests/test_integration_real_models.py -v
```

Use `make check` to run the lint, format, typecheck, and test targets together, or `make help` to list every shortcut in [`Makefile`](Makefile).

Coverage is configured in `pyproject.toml` (`[tool.coverage.run]` / `[tool.coverage.report]`). `source = ["src/lance_video"]`, branch coverage on, and the usual sentinel lines (`if TYPE_CHECKING:`, `raise NotImplementedError`, `if __name__ == .__main__.:`, `pragma: no cover`) are excluded. CI enforces `--cov-fail-under=90`. The main remaining uncovered regions are the Gradio event-handler closures inside `ui_app.build_app` and the lazy real-model loaders covered only under `LV_INTEGRATION=1`.

### pre-commit

```bash
uv run pre-commit install            # one-time: wires the git pre-commit hook
uv run pre-commit run --all-files    # run every hook against the whole tree
```

`.pre-commit-config.yaml` ships with:

- the standard hygiene hooks (`trailing-whitespace`, `end-of-file-fixer`, `check-yaml`, `check-toml`, `check-added-large-files`, `check-merge-conflict`, `mixed-line-ending`),
- `ruff-check --fix` and `ruff-format` (lint auto-fix + formatting on commit),
- `ty` (Astral's type checker, scoped to `src/` via `[tool.ty.src]`).

pytest is intentionally **not** a hook as the time it takes would make `git commit` painful. Run it explicitly, or wire it as a pre-push hook if you want to be safer.

Every Python module has unit tests against a deterministic 10 s color-bar fixture video. The model wrappers are tested with hash-based fakes (no real Whisper / e5 / SigLIP 2 weights downloaded during `pytest`). The opt-in integration suite loads the real models and is what would have caught the `sentencepiece` and `transformers 5.x ModelOutput` bugs earlier.

## Known limitations

- **Pipeline is sequential per video.** `--workers` is reserved; a `ProcessPoolExecutor` is a follow-up because the embedder instances aren't easily pickleable.
- **The local model is slow and can be wrong.** A 75-minute film took about half an hour to ingest with `semantic` cuts, plus about 13 minutes for scene cards. Titles, summaries and cards are the model's own words, so check anything that matters against the clip.
- **Partly analyzed stores favor segments with cards.** Run `lance-video analyze` on every video, not just some.
- **Video IDs are path-based.** `video_id` is `sha256(absolute_path)[:16]`, so moving or renaming a file leaves its old entry in the database until deleted.
- **Free-form queries pay encoding cost on every search.** e5 ~50 ms, SigLIP 2 ~30 ms on warm CPU. Imperceptible to humans, but worth noting for high-QPS serving.
- **Ingest re-encodes clips.** Stored clips are cut with frame-accurate seeking and normalized to H.264 `yuv420p` / AAC (`ClipStage` uses `precise=True`) so audio, video, and transcript windows line up and play cleanly in browsers. Clips written by older versions were stream-copied (keyframe-snapped) — re-ingest with `--force` to regenerate them.
- **Switching embedding models needs `--force`.** Ingesting a populated store with a different text/vision model is rejected (`EmbeddingModelMismatch`) to avoid mixing embedding spaces; a full `--force` re-ingest is required to switch.
- **First run downloads ~5–6 GB of weights.** Whisper, e5-instruct, and SigLIP 2 are fetched into `~/.cache/huggingface` on first use.
- **Python 3.15 is not yet supported.** `onnxruntime` currently publishes wheels through Python 3.14.
