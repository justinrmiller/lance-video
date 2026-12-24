# CLI and UI reference

## CLI

The entry point is `lance-video` (Typer app in `cli.py`); run any command with
`uv run lance-video <command>`. Seven commands: `ingest`, `search`, `info`,
`reindex`, `mindmap`, `analyze`, `ui`.

### `ingest`

Index a directory (or a single video) into the store.

```bash
uv run lance-video ingest ./videos --db-path ./lance-video.db
```

| Flag | Default | Notes |
|---|---|---|
| `PATH` (arg) | — | Directory to walk, or a single video (must exist). |
| `--segment-by` | `semantic` | `semantic` has a local model cut where the subject or scene changes and title each part; `fixed` cuts at equal intervals. |
| `--describe-pictures/--no-describe-pictures` | on | `semantic` only. The model also looks at each shot. Slower, but films need it. |
| `--vlm-url` | `http://127.0.0.1:8080` | `llama-server` or `mlx_vlm.server`, needed for `semantic`. If none is running, `llama-server` is started when it and a Qwen 4 GGUF are on this machine (`LV_VLM_GGUF` picks another file). |
| `--vlm-model` | `default` | Model name. Only `mlx_vlm.server` needs it. |
| `--segment-seconds`, `-s` | `30.0` | `fixed` only. Segment length. |
| `--overlap-seconds`, `-o` | `0.0` | `fixed` only. Adjacent-window overlap; must be `< segment_seconds`. |
| `--merge-short-tail / --no-merge-short-tail` | on | `fixed` only. Fold a too-short final window into the previous one. |
| `--min-tail-seconds` | `5.0` | `fixed` only. Threshold for the tail merge. |
| `--sentence-snap-tolerance` | `0.0` | `fixed` only. Snap window edges to sentence ends within this many seconds (`0` = off). |
| `--frame-position` | `0.5` | Keyframe position within a window (`0`=start, `1`=end); clamped. |
| `--frames-per-segment` | `1` | Frames stored and visually indexed per segment (1–12). Above 1 they are spread evenly and the main keyframe is the one nearest `--frame-position`. Changing it re-ingests. |
| `--frame-jpeg-quality` | `85` | Keyframe JPEG quality. |
| `--frame-max-long-edge` | `512` | Downscale keyframe long edge to this. |
| `--workers` | `1` | Reserved; ingest is currently sequential. |
| `--device` | `auto` | `auto` / `cuda` / `mps` / `cpu`. Applies to Whisper and both embedders. |
| `--whisper-model` | `small.en` | faster-whisper checkpoint. |
| `--text-embed-model` | e5-instruct | Must match the store's model unless `--force`. |
| `--vision-embed-model` | siglip2-so400m | Must match the store's model unless `--force`. |
| `--db-path` | `./lance-video.db` | LanceDB location (local dir or `s3://…`). |
| `--include` | `*.mp4,*.mkv,*.mov,*.webm` | Comma-separated case-insensitive include globs. |
| `--exclude` | (none) | Comma-separated case-insensitive exclude globs. |
| `--force` | off | Re-ingest even if already indexed; also allows switching embedding models. |
| `--dry-run` | off | Walk + list matched files; no probe or writes. |

Exit codes: `1` if nothing matched, `2` if any video failed, on invalid flags, or
on an embedding model mismatch.

### `search`

```bash
uv run lance-video search "artificial intelligence" --mode text  --limit 5
uv run lance-video search "a person at a desk"       --mode visual
uv run lance-video search --image ./query.jpg        --mode visual
uv run lance-video search "computer chronicles"      --mode multi --visual-weight 0.4
uv run lance-video search "a woman alone" --mood frightening --place cellar
```

| Flag | Default | Notes |
|---|---|---|
| `QUERY` (arg) | `""` | Text query; omit only when using `--image` in visual mode. |
| `--image` | — | Image file to use as a visual query (`visual` mode only; don't pass `QUERY` too). |
| `--mode` | `text` | `text` / `visual` / `multi`. |
| `--limit` | `10` | Max hits. |
| `--visual-weight` | `0.4` | `multi` only; weight on the SigLIP leg, in `[0, 1]`. |
| `--filter` | — | Raw SQL `WHERE` applied before fusion. |
| `--kind` | — | Only segments whose scene card has this kind: `dialogue`, `action`, `talk`, `slide or screen`, `demo`, `question and answer`, `montage`, `credits` or `other`. |
| `--mood` | — | `neutral`, `tense`, `frightening`, `sad`, `joyful`, `funny`, `romantic`, `mysterious`, `angry`, `calm` or `triumphant`. |
| `--setting` | — | `indoors`, `outdoors`, `both` or `unclear`. |
| `--time-of-day` | — | `day`, `night`, `dawn or dusk` or `unclear`. |
| `--place` | — | Part of the card's place, such as `cellar`. |
| `--db-path` | `./lance-video.db` | Local path (must exist) or remote URI such as `s3://…`. |
| `--device` | `auto` | Device for query encoding. |
| `--text-embed-model` / `--vision-embed-model` | store's, then default | Override the encoder used for the query. |

Model defaults come from what the DB was built with (the `_metadata` row), then
the built-in defaults. Output is a ranked list with score, path, time range, a
text snippet, what is seen if there is a scene card, and a `file://…#t=` deep link.
The five card filters work in every mode and leave out segments without a card (see
`analyze`).

### `info`

Prints DB path, video/segment counts, the persisted embedding models, and every
index on the `segments` table. Accepts local paths (must exist) or `s3://…` URIs.

### `reindex`

Drops and rebuilds the FTS + vector indexes (`ensure_indexes(replace=True)`).
Accepts local paths (must exist) or `s3://…` URIs.

### `mindmap`

Prints each video's mind map as an outline: a summary of the whole video, its main
themes, and the parts in each. Maps are made during `semantic` ingests; for videos
without one this builds and stores it, which needs the model server.

| Flag | Default | Notes |
|---|---|---|
| `NAME` (arg) | every video | Part of a video's path. |
| `--rebuild` | off | Build again even if one is stored. |
| `--vlm-url` / `--vlm-model` | as for `ingest` | The model server. |
| `--db-path` | `./lance-video.db` | Must exist. |

### `analyze`

Makes a **scene card** for each segment of videos already ingested, with the local
model: a description, the kind of scene, place, indoors or outdoors, time of day, mood,
people, actions, objects, topics and on-screen text. It takes roughly 10 to 15 seconds
per segment on an M-series Mac. Each card is saved as it is made, so you can stop with Ctrl-C and run
it again to continue. A segment that fails is reported and retried on the next run.
`text` and `multi` searches then look at the cards too. Analyze every video, since segments with a card tend
to rank above those without.

```bash
uv run lance-video analyze              # every video
uv run lance-video analyze "haunted"    # videos with this in their path
```

| Flag | Default | Notes |
|---|---|---|
| `NAME` (arg) | every video | Part of a video's path. |
| `--rebuild` | off | Replace cards already made. |
| `--vlm-url` / `--vlm-model` | as for `ingest` | The model server. |
| `--db-path` | `./lance-video.db` | Must exist. |
| `--device` | `auto` | For the text embedding model. |

Exit codes: `1` if any segment failed, `2` if nothing matched or the model server is
missing.

### `ui`

Launches the Gradio app.

| Flag | Default |
|---|---|
| `--db-path` | `./lance-video.db` (local dir or `s3://…`) |
| `--host` | `127.0.0.1` |
| `--port` | `7860` |
| `--device` | `auto` |
| `--share` | off (ask Gradio for a temporary public URL) |

If the DB path doesn't exist, an empty store is created so the UI can launch cold
and you can ingest from the Ingest tab.

## UI

`build_context` opens the store and (lazily) loads the embedders; `build_app`
constructs the Blocks; `launch` starts the server. The footer ("Use via API /
Built with Gradio") is hidden via a `css` rule on `launch`.

The pure functions `run_search(ctx, query, mode, image, limit, sql_filter,
visual_weight, card_filter)` and `play_clip(ctx, raw_hits, selected_index)` are plain Python
and unit-tested without Gradio (`tests/test_ui_app.py`).

### Ingest tab
Runs the full pipeline from the browser. Point at a directory (or single file;
defaults to `./videos`), set case-insensitive include / exclude globs, **Discover**
to preview matches, tune the segmentation options (only those for the selected
`segment_by` are shown) and frame sliders, then **Run ingest** — a streaming generator yields
`IngestProgress` updates as each stage starts and finishes. **Cancel** sets a
cooperative cancellation flag so the run stops cleanly mid-run before writing
the in-flight video while keeping already-completed videos indexed. The Whisper
transcriber loads lazily on first run; the search embedders load at app start.

### Search tab
- **Query** textbox, **Mode** radio (`text` / `visual` / `multi`), **Limit** and
  **Visual weight** sliders, an optional **Query image** upload, and an optional
  **SQL filter**. **Scene card filters** keep only segments whose card has a kind, mood,
  setting, time of day or place, in every mode.
- Results render as a **table** (`gr.Dataframe`, columns `# · score · title ·
  time · text · video`) **below** the video player. `run_search` returns `(table_rows,
  raw_hits)`; the raw hits (`SearchHit`s) are stashed in a `gr.State`.
- **Click a row** → `results_table.select` → `_on_select` resolves the row index
  against the stashed hits and `play_clip` streams that segment's `clip_bytes`
  into the `gr.Video` player above the table, with the segment's title, summary and scene card.

### Mind map tab
Shows what a whole video is about: a summary, then the video in the middle of a map
with its themes around it and the parts about each theme outside them. Clicking a
part (or pressing Enter on it) plays its clip and shows its summary; clicking a theme
shows what the video says about it. **Build mind map** makes or remakes the map with
the model server set in the Ingest tab.

`mindmap.build_mind_map` has the model group the numbered parts and then makes sure
each is used exactly once. `mindmap.render_mind_map` draws the SVG, and `MIND_MAP_JS`
reports clicks through `gr.HTML`.

### Database tab
Auto-refreshes when you switch to it. Shows stats markdown (counts, embedding
models, the local model a `semantic` ingest would use now, indexes); a collapsed
**Schema** section read from the live tables, with notes from `schema.py`; a videos dataframe (click a row to load that video's segments
and keyframe gallery; `segmented_by` shows how it was cut); the segments in order
with their titles and summaries, like chapters; a clip player and full keyframe side by side (click
a gallery frame or a segment row to fill both from the stored blobs); a **Rebuild indexes** button (updates stats);
a collapsed **Scene cards** section (below); and a collapsed "Danger zone" that
deletes the selected video and its segments behind an "I understand" checkbox.

**Scene cards** makes them for the selected video or every video, like
`lance-video analyze`, using the model server set in the Ingest tab.
`run_analyze_streaming` yields progress after each card. **Cancel** takes effect once the
current segment is done; finished cards are kept, and analyzing again continues from
there. The videos table counts each video's `cards`, and a segment's card shows under the
player.

### Guide tab
An in-app reference explaining how the **Ingest**, **Search**, **Mind map**,
**Database**, and **Guide** tabs work and what each control does.

> Note: the model identifiers used by the UI Ingest tab come from `ctx` (resolved
> from the store's `_metadata` or the defaults), so ingesting through the UI
> stays consistent with the store's embedding models.
