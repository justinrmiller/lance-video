from __future__ import annotations

import time
from pathlib import Path
from typing import Any, cast, get_args

import typer

from lance_video import discovery, mindmap, pipeline, scene_cards, search, store
from lance_video.config import (
    DEFAULT_INCLUDE,
    MAX_FRAMES_PER_SEGMENT,
    Config,
    FrameSamplingConfig,
    SegmentationConfig,
    SegmentStrategy,
)
from lance_video.device import resolve_device
from lance_video.embed_text import DEFAULT_TEXT_MODEL, get_text_embedder
from lance_video.embed_vision import DEFAULT_VISION_MODEL, get_vision_embedder
from lance_video.transcribe import get_transcriber
from lance_video.vlm import DEFAULT_VLM_MODEL, DEFAULT_VLM_URL, LocalVLM, VLMError

app = typer.Typer(
    add_completion=False,
    help="lance-video: index a directory of videos into a LanceDB store.",
    no_args_is_help=True,
)


@app.callback()
def _root() -> None:
    """lance-video: pipelines and search over a LanceDB video index."""
    # The presence of this callback forces typer to keep `ingest` (and future
    # `search`/`info`/`reindex`) as subcommands rather than collapsing them.


def _split_csv(value: str | None) -> tuple[str, ...]:
    if not value:
        return ()
    return tuple(part.strip() for part in value.split(",") if part.strip())


def _one_of(choices: Any) -> str:
    return " | ".join(get_args(choices))


def _resolve_db_path(db_path: str, *, must_exist: bool = False) -> Path | str:
    target = store.normalize_db_path(db_path)
    if must_exist and isinstance(target, Path) and not target.exists():
        typer.echo(f"no database at {target}", err=True)
        raise typer.Exit(code=2)
    return target


@app.command()
def ingest(
    path: Path = typer.Argument(..., exists=True, help="Directory to walk, or a single video."),
    segment_by: str = typer.Option(
        "semantic",
        "--segment-by",
        help="semantic: a local model cuts where the subject or scene changes; "
        "fixed: cut at equal intervals.",
    ),
    describe_pictures: bool = typer.Option(
        True,
        "--describe-pictures/--no-describe-pictures",
        help="Semantic only: have the model look at each shot. Slower, but films need it.",
    ),
    vlm_url: str = typer.Option(
        DEFAULT_VLM_URL, "--vlm-url", help="llama-server or mlx_vlm.server, for semantic."
    ),
    vlm_model: str = typer.Option(
        DEFAULT_VLM_MODEL, "--vlm-model", help="Model name; only mlx_vlm.server needs it."
    ),
    segment_seconds: float = typer.Option(
        30.0, "--segment-seconds", "-s", help="Fixed only: segment length."
    ),
    overlap_seconds: float = typer.Option(0.0, "--overlap-seconds", "-o"),
    merge_short_tail: bool = typer.Option(True, "--merge-short-tail/--no-merge-short-tail"),
    min_tail_seconds: float = typer.Option(
        5.0,
        "--min-tail-seconds",
        help="Merge a trailing segment shorter than this into the prior one.",
    ),
    sentence_snap_tolerance: float = typer.Option(0.0, "--sentence-snap-tolerance"),
    frame_position: float = typer.Option(0.5, "--frame-position"),
    frames_per_segment: int = typer.Option(
        1,
        "--frames-per-segment",
        min=1,
        max=MAX_FRAMES_PER_SEGMENT,
        help="Frames sampled and visually indexed per segment; more than 1 are spread evenly.",
    ),
    frame_jpeg_quality: int = typer.Option(85, "--frame-jpeg-quality"),
    frame_max_long_edge: int = typer.Option(512, "--frame-max-long-edge"),
    workers: int = typer.Option(1, "--workers", min=1),
    device: str = typer.Option("auto", "--device", help="auto|cuda|mps|cpu"),
    whisper_model: str = typer.Option("small.en", "--whisper-model"),
    text_embed_model: str = typer.Option(DEFAULT_TEXT_MODEL, "--text-embed-model"),
    vision_embed_model: str = typer.Option(DEFAULT_VISION_MODEL, "--vision-embed-model"),
    db_path: str = typer.Option("./lance-video.db", "--db-path"),
    include: str = typer.Option(",".join(DEFAULT_INCLUDE), "--include"),
    exclude: str = typer.Option("", "--exclude"),
    force: bool = typer.Option(False, "--force", help="Re-ingest even if already indexed."),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Walk + list matched files; no probe or writes."
    ),
) -> None:
    """Index a directory (or a single video) into the LanceDB store."""
    target_db = _resolve_db_path(db_path)
    try:
        cfg = Config(
            segmentation=SegmentationConfig(
                strategy=cast(SegmentStrategy, segment_by),  # validated by the model
                describe_pictures=describe_pictures,
                segment_seconds=segment_seconds,
                overlap_seconds=overlap_seconds,
                merge_short_tail=merge_short_tail,
                min_tail_seconds=min_tail_seconds,
                sentence_snap_tolerance_seconds=sentence_snap_tolerance,
            ),
            frames=FrameSamplingConfig(
                position=frame_position,
                frames_per_segment=frames_per_segment,
                jpeg_quality=frame_jpeg_quality,
                max_long_edge=frame_max_long_edge,
            ),
            whisper_model=whisper_model,
            text_embed_model=text_embed_model,
            vision_embed_model=vision_embed_model,
            vlm_url=vlm_url,
            vlm_model=vlm_model,
            device=device,
            db_path=target_db,
            include=_split_csv(include) or DEFAULT_INCLUDE,
            exclude=_split_csv(exclude),
            workers=workers,
        )
    except ValueError as exc:
        typer.echo(f"invalid configuration: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    paths = discovery.walk(path, include=cfg.include, exclude=cfg.exclude)
    if not paths:
        typer.echo(f"no videos matched under {path}")
        raise typer.Exit(code=1)

    typer.echo(f"discovered {len(paths)} video(s) under {path}")

    if dry_run:
        for p in paths:
            typer.echo(f"  {p}")
        return

    db = store.connect(cfg.db_path)
    tables = store.ensure_tables(db)
    try:
        store.assert_or_set_embedding_models(
            tables,
            text_embed_model=cfg.text_embed_model,
            vision_embed_model=cfg.vision_embed_model,
            force=force,
        )
    except store.EmbeddingModelMismatch as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from exc

    typer.echo(f"loading transcriber model ({cfg.whisper_model}, device={cfg.device})")
    transcriber = get_transcriber(cfg.whisper_model, device=cfg.device)
    typer.echo(f"loading text embedding model ({cfg.text_embed_model}, device={cfg.device})")
    text_embedder = get_text_embedder(cfg.text_embed_model, device=cfg.device)
    typer.echo(f"loading vision embedding model ({cfg.vision_embed_model}, device={cfg.device})")
    vision_embedder = get_vision_embedder(cfg.vision_embed_model, device=cfg.device)

    t_batch = time.perf_counter()
    reported_live = False

    def _echo_result(r: pipeline.ProcessResult) -> None:
        if r.ok and not r.skipped:
            typer.echo(f"  ok      {r.path}  ({r.segments_written} segments, {r.elapsed_s:.1f}s)")
        elif r.skipped:
            typer.echo(f"  skip    {r.path}  ({r.skip_reason or 'already indexed'})")
        else:
            typer.echo(f"  FAILED  {r.path}  {r.error}")

    def _on_video_start(idx: int, total: int, p: Path) -> None:
        typer.echo(f"[{idx}/{total}] {p}")

    def _on_stage(ev: pipeline.StageProgress) -> None:
        typer.echo(pipeline.format_stage_event(ev))

    def _on_video_done(_idx: int, _total: int, r: pipeline.ProcessResult) -> None:
        nonlocal reported_live
        reported_live = True
        _echo_result(r)

    def _on_index(summary: str) -> None:
        typer.echo(f"indexes: {summary}")

    batch = pipeline.process_directory(
        path,
        cfg,
        tables,
        transcriber=transcriber,
        text_embedder=text_embedder,
        vision_embedder=vision_embedder,
        force=force,
        on_video_start=_on_video_start,
        on_stage=_on_stage,
        on_video_done=_on_video_done,
        on_index=_on_index,
    )

    if not reported_live:
        for r in batch.results:
            _echo_result(r)

    typer.echo(
        f"done — succeeded={batch.succeeded} skipped={batch.skipped} "
        f"failed={batch.failed} segments_written={batch.written} "
        f"({time.perf_counter() - t_batch:.1f}s)"
    )
    if batch.failed:
        raise typer.Exit(code=2)


@app.command("mindmap")
def mindmap_cmd(
    name: str = typer.Argument("", help="Part of a video's path; empty for every video."),
    rebuild: bool = typer.Option(False, "--rebuild", help="Build again even if one is stored."),
    vlm_url: str = typer.Option(DEFAULT_VLM_URL, "--vlm-url"),
    vlm_model: str = typer.Option(DEFAULT_VLM_MODEL, "--vlm-model"),
    db_path: str = typer.Option("./lance-video.db", "--db-path"),
) -> None:
    """Print each video's mind map, building it with the local model if needed."""
    target = _resolve_db_path(db_path, must_exist=True)
    tables = store.ensure_tables(store.connect(target))
    videos = [v for v in store.list_video_names(tables) if name.lower() in v.name.lower()]
    if not videos:
        typer.echo("no matching videos", err=True)
        raise typer.Exit(code=2)
    failed = False
    for video in videos:
        typer.echo(f"\n{video.name}")
        try:
            mind_map = mindmap.ensure_mind_map(
                tables, LocalVLM(vlm_url, vlm_model), video.video_id, rebuild=rebuild
            )
        except (VLMError, ValueError) as exc:
            typer.echo(f"  {exc}", err=True)
            failed = True
            continue
        branches = mindmap.video_branches(tables, video.video_id)
        typer.echo(f"{mind_map.summary}\n")
        for theme in mind_map.themes:
            typer.echo(f"{theme.title} — {theme.summary}")
            for idx in theme.segments:
                typer.echo(f"  {branches[idx].time}  {branches[idx].title}")
    if failed:
        raise typer.Exit(code=2)


@app.command("analyze")
def analyze_cmd(
    name: str = typer.Argument("", help="Part of a video's path; empty for every video."),
    rebuild: bool = typer.Option(False, "--rebuild", help="Replace the cards already made."),
    vlm_url: str = typer.Option(DEFAULT_VLM_URL, "--vlm-url"),
    vlm_model: str = typer.Option(DEFAULT_VLM_MODEL, "--vlm-model"),
    db_path: str = typer.Option("./lance-video.db", "--db-path"),
    device: str = typer.Option("auto", "--device"),
) -> None:
    """Describe what each segment shows, with the local model.

    Makes a scene card per segment: a description, the kind of scene, place, mood,
    people, objects, topics and on-screen text. Stop it any time; running it again
    continues with the segments that have no card yet.
    """
    try:
        resolve_device(device)
        vlm = LocalVLM(vlm_url, vlm_model)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from exc
    target = _resolve_db_path(db_path, must_exist=True)
    tables = store.ensure_tables(store.connect(target))
    videos = [v for v in store.list_video_names(tables) if name.lower() in v.name.lower()]
    if not videos:
        typer.echo("no matching videos", err=True)
        raise typer.Exit(code=2)
    failed = 0
    embedder = None
    for video in videos:
        typer.echo(f"\n{video.name}")
        segments = scene_cards.segments_to_do(tables, video.video_id, rebuild=rebuild)
        if not segments:
            typer.echo("  every segment already has a card")
            search.ensure_indexes(tables)
            continue
        made = 0
        try:
            if embedder is None:
                vlm.check()
                # The store's own text model, so cards can be compared with its segments.
                text_model, _ = store.get_embedding_models(tables)
                embedder = get_text_embedder(text_model or DEFAULT_TEXT_MODEL, device)
            started = time.monotonic()
            results = scene_cards.make_cards(tables, vlm, embedder, video.video_id, segments)
            for n, result in enumerate(results, start=1):
                seconds = time.monotonic() - started
                when = search.format_time_range(result.start_s, result.end_s)
                note = result.card.description if result.card else f"FAILED: {result.error}"
                typer.echo(f"  [{n}/{len(segments)}] {when} ({seconds:.0f}s)  {note}")
                made += result.card is not None
                failed += result.card is None
                started = time.monotonic()
        except (VLMError, ValueError) as exc:
            typer.echo(f"  {exc}", err=True)
            raise typer.Exit(code=2) from exc
        finally:
            if made:
                tables.scene_cards.optimize()  # each card was a write of its own
                search.ensure_indexes(tables)
        typer.echo(f"  {made} cards made")
    if failed:
        typer.echo(f"\n{failed} segments failed; run analyze again to retry them", err=True)
        raise typer.Exit(code=1)


@app.command("search")
def search_cmd(
    query: str = typer.Argument("", help="Text query (omit if using --image)."),
    image: Path | None = typer.Option(None, "--image", help="Use an image as query (visual mode)."),
    limit: int = typer.Option(10, "--limit", min=1),
    mode: str = typer.Option("text", "--mode", help="text | visual | multi"),
    visual_weight: float = typer.Option(0.4, "--visual-weight", min=0.0, max=1.0),
    sql_filter: str | None = typer.Option(None, "--filter", help="SQL WHERE expression"),
    kind: str | None = typer.Option(None, "--kind", help=_one_of(scene_cards.Kind)),
    mood: str | None = typer.Option(None, "--mood", help=_one_of(scene_cards.Mood)),
    setting: str | None = typer.Option(None, "--setting", help=_one_of(scene_cards.Setting)),
    time_of_day: str | None = typer.Option(
        None, "--time-of-day", help=_one_of(scene_cards.TimeOfDay)
    ),
    place: str | None = typer.Option(None, "--place", help="Part of the place, such as cellar."),
    db_path: str = typer.Option("./lance-video.db", "--db-path"),
    device: str = typer.Option("auto", "--device"),
    text_embed_model: str | None = typer.Option(None, "--text-embed-model"),
    vision_embed_model: str | None = typer.Option(None, "--vision-embed-model"),
) -> None:
    """Search the LanceDB store in text / visual / multi mode.

    --kind, --mood, --setting, --time-of-day and --place use the scene cards that
    `analyze` makes, so they leave out segments without one.
    """
    for flag, value, choices in (
        ("--kind", kind, scene_cards.Kind),
        ("--mood", mood, scene_cards.Mood),
        ("--setting", setting, scene_cards.Setting),
        ("--time-of-day", time_of_day, scene_cards.TimeOfDay),
    ):
        if value is not None and value not in get_args(choices):
            typer.echo(f"unknown {flag} {value!r}; expected {_one_of(choices)}", err=True)
            raise typer.Exit(code=2)
    card_filter = store.card_filter_sql(
        kind=kind, setting=setting, time_of_day=time_of_day, mood=mood, place=place
    )
    if mode not in {"text", "visual", "multi"}:
        typer.echo(f"unknown --mode {mode!r}; expected text | visual | multi", err=True)
        raise typer.Exit(code=2)
    try:
        resolve_device(device)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from exc

    q = query.strip()
    if mode in {"text", "multi"} and image is not None:
        typer.echo("--image is only supported in visual mode", err=True)
        raise typer.Exit(code=2)
    if mode == "text" and not q:
        typer.echo("text mode requires a QUERY string", err=True)
        raise typer.Exit(code=2)
    if mode == "visual":
        if image is not None and q:
            typer.echo("visual mode accepts either QUERY or --image, not both", err=True)
            raise typer.Exit(code=2)
        if image is None and not q:
            typer.echo("visual mode requires QUERY or --image", err=True)
            raise typer.Exit(code=2)
        if image is not None and not image.is_file():
            typer.echo(f"image not found: {image}", err=True)
            raise typer.Exit(code=2)
    if mode == "multi" and not q:
        typer.echo("multi mode requires a QUERY string", err=True)
        raise typer.Exit(code=2)

    target_db = _resolve_db_path(db_path, must_exist=True)
    db = store.connect(target_db)
    tables = store.ensure_tables(db)

    # Default models come from what the DB was built with; fall back to built-in defaults.
    stored_text, stored_vision = store.get_embedding_models(tables)
    text_model = text_embed_model or stored_text or DEFAULT_TEXT_MODEL
    vision_model = vision_embed_model or stored_vision or DEFAULT_VISION_MODEL

    try:
        if mode == "text":
            text_embedder = get_text_embedder(text_model, device=device)
            hits = search.search_text(
                tables,
                text_embedder,
                q,
                limit=limit,
                sql_filter=sql_filter,
                card_filter=card_filter,
            )
        elif mode == "visual":
            vision_embedder = get_vision_embedder(vision_model, device=device)
            hits = search.search_visual(
                tables,
                vision_embedder,
                query=q if image is None else None,
                image=image,
                limit=limit,
                sql_filter=sql_filter,
                card_filter=card_filter,
            )
        else:  # multi
            text_embedder = get_text_embedder(text_model, device=device)
            vision_embedder = get_vision_embedder(vision_model, device=device)
            hits = search.search_multi(
                tables,
                text_embedder,
                vision_embedder,
                q,
                limit=limit,
                visual_weight=visual_weight,
                sql_filter=sql_filter,
                card_filter=card_filter,
            )
    except (ValueError, RuntimeError) as exc:
        typer.echo(f"search failed: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    if not hits:
        typer.echo("no results")
        if card_filter and tables.scene_cards.count_rows() == 0:
            typer.echo("there are no scene cards to filter on; run lance-video analyze first")
        return

    for rank, hit in enumerate(hits, start=1):
        snippet = (hit.text or "").strip().replace("\n", " ")
        if len(snippet) > 120:
            snippet = snippet[:117] + "..."
        path = hit.relative_path or hit.source_path
        typer.echo(f"{rank}. [{hit.score:.3f}] {path} @ {hit.time_range()}")
        if hit.title:
            typer.echo(f"   {hit.title}")
        if hit.frame_t_s is not None:
            typer.echo(f"   frame: {search.format_timestamp(hit.frame_t_s)}")
        if snippet:
            typer.echo(f'   "{snippet}"')
        if hit.description:
            typer.echo(f"   seen: {hit.description}")
        typer.echo(f"   open: {hit.deep_link()}")


@app.command("info")
def info_cmd(
    db_path: str = typer.Option("./lance-video.db", "--db-path"),
) -> None:
    """Report row counts, embedding models, and segment-table indexes."""
    target_db = _resolve_db_path(db_path, must_exist=True)
    db = store.connect(target_db)
    tables = store.ensure_tables(db)
    info = search.db_info(tables, db_path=target_db)

    typer.echo(f"db: {info.db_path}")
    typer.echo(f"videos:   {info.videos}")
    typer.echo(f"segments: {info.segments}")
    typer.echo(f"frames:   {info.frames}")
    typer.echo(f"cards:    {info.scene_cards}")
    typer.echo("embedding models:")
    typer.echo(f"  text:   {info.text_embed_model or '(not set)'}")
    typer.echo(f"  vision: {info.vision_embed_model or '(not set)'}")
    typer.echo("segment indexes:")
    if info.segment_indexes:
        for name in info.segment_indexes:
            typer.echo(f"  - {name}")
    else:
        typer.echo("  (none)")


@app.command("reindex")
def reindex_cmd(
    db_path: str = typer.Option("./lance-video.db", "--db-path"),
) -> None:
    """Drop and rebuild the word and vector indexes that search uses."""
    target_db = _resolve_db_path(db_path, must_exist=True)
    db = store.connect(target_db)
    tables = store.ensure_tables(db)
    status = search.ensure_indexes(tables, replace=True)
    typer.echo(f"fts_text:           {status.fts_text}")
    typer.echo(f"vec_text_embedding: {status.vec_text}")
    typer.echo(f"vec_visual_embed:   {status.vec_visual}")
    typer.echo(f"vec_frames:         {status.vec_frames}")
    typer.echo(f"fts_cards:          {status.fts_cards}")
    typer.echo(f"vec_cards:          {status.vec_cards}")


@app.command("ui")
def ui_cmd(
    db_path: str = typer.Option("./lance-video.db", "--db-path"),
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(7860, "--port"),
    device: str = typer.Option("auto", "--device"),
    share: bool = typer.Option(False, "--share", help="Ask Gradio for a temporary public URL."),
) -> None:
    """Launch the Gradio web UI.

    Loads the LanceDB store at `--db-path`, lazily instantiates the e5 +
    SigLIP embedders (so queries are encoded on the server, not in the
    browser), and starts a Gradio server on `--host:--port`.
    """
    # Lazy import — gradio brings in a sizeable web stack and we don't want
    # `lance-video --help` to pay for it.
    from lance_video.ui_app import launch

    launch(db_path=_resolve_db_path(db_path), host=host, port=port, device=device, share=share)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
