from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from lance_video import cli as cli_mod
from lance_video.cli import app

runner = CliRunner()


def test_help_lists_ingest_command() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "ingest" in result.stdout


def test_ingest_dry_run_lists_videos(tmp_path: Path, fixture_video: Path) -> None:
    """`--dry-run` walks + reports and writes nothing. It also exercises the
    full CLI argument plumbing without forcing the test to load real
    embedders."""
    root = tmp_path / "root"
    root.mkdir()
    shutil.copy(fixture_video, root / "a.mp4")
    shutil.copy(fixture_video, root / "b.mp4")

    result = runner.invoke(app, ["ingest", str(root), "--dry-run"])
    assert result.exit_code == 0, result.stdout
    assert "discovered 2 video(s)" in result.stdout
    assert "a.mp4" in result.stdout
    assert "b.mp4" in result.stdout


def test_ingest_no_matches_exits_nonzero(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    result = runner.invoke(app, ["ingest", str(empty), "--dry-run"])
    assert result.exit_code == 1
    assert "no videos matched" in result.stdout


def test_ingest_end_to_end_with_injected_fakes(
    tmp_path: Path, fixture_video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Patch the model-loading functions used by the CLI so we can exercise
    the actual ingest command without downloading any weights."""
    from tests._fakes import fake_text_embedder, fake_transcriber, fake_vision_embedder

    monkeypatch.setattr(cli_mod, "get_transcriber", lambda *a, **kw: fake_transcriber())
    monkeypatch.setattr(cli_mod, "get_text_embedder", lambda *a, **kw: fake_text_embedder())
    monkeypatch.setattr(cli_mod, "get_vision_embedder", lambda *a, **kw: fake_vision_embedder())

    root = tmp_path / "src"
    root.mkdir()
    shutil.copy(fixture_video, root / "vid.mp4")
    db_path = tmp_path / "db"

    result = runner.invoke(
        app,
        [
            "ingest",
            str(root),
            "--segment-by",
            "fixed",
            "--segment-seconds",
            "2",
            "--no-merge-short-tail",
            "--db-path",
            str(db_path),
            "--frame-max-long-edge",
            "128",
            "--frame-jpeg-quality",
            "60",
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert "[1/1]" in result.stdout
    assert "[1/8] probe" in result.stdout
    assert "[8/8] write" in result.stdout
    assert "indexes:" in result.stdout
    assert "succeeded=1" in result.stdout
    assert "segments_written=5" in result.stdout
    assert db_path.exists()


# ---- search / info / reindex ------------------------------------------------


def _build_ingested_db(
    tmp_path: Path,
    fixture_video: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    """Run a full CLI ingest with fake models so search/info tests have data."""
    from tests._fakes import fake_text_embedder, fake_transcriber, fake_vision_embedder

    monkeypatch.setattr(cli_mod, "get_transcriber", lambda *a, **kw: fake_transcriber())
    monkeypatch.setattr(cli_mod, "get_text_embedder", lambda *a, **kw: fake_text_embedder())
    monkeypatch.setattr(cli_mod, "get_vision_embedder", lambda *a, **kw: fake_vision_embedder())

    src = tmp_path / "src"
    src.mkdir()
    shutil.copy(fixture_video, src / "vid.mp4")
    db_path = tmp_path / "db"
    result = runner.invoke(
        app,
        [
            "ingest",
            str(src),
            "--segment-by",
            "fixed",
            "--segment-seconds",
            "2",
            "--no-merge-short-tail",
            "--db-path",
            str(db_path),
            "--frame-max-long-edge",
            "128",
            "--frame-jpeg-quality",
            "60",
        ],
    )
    assert result.exit_code == 0, result.stdout
    return db_path


def test_info_after_ingest(
    tmp_path: Path, fixture_video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = _build_ingested_db(tmp_path, fixture_video, monkeypatch)
    result = runner.invoke(app, ["info", "--db-path", str(db_path)])
    assert result.exit_code == 0, result.stdout
    assert "videos:" in result.stdout
    assert "segments:" in result.stdout
    assert "embedding models:" in result.stdout


def test_info_missing_db(tmp_path: Path) -> None:
    result = runner.invoke(app, ["info", "--db-path", str(tmp_path / "nope")])
    assert result.exit_code == 2
    assert "no database" in result.stderr


def test_reindex_after_ingest(
    tmp_path: Path, fixture_video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = _build_ingested_db(tmp_path, fixture_video, monkeypatch)
    result = runner.invoke(app, ["reindex", "--db-path", str(db_path)])
    assert result.exit_code == 0, result.stdout
    assert "fts_text:" in result.stdout


def test_search_text_via_cli(
    tmp_path: Path, fixture_video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = _build_ingested_db(tmp_path, fixture_video, monkeypatch)
    # Build FTS first so the hybrid path has both legs.
    runner.invoke(app, ["reindex", "--db-path", str(db_path)])

    result = runner.invoke(
        app,
        ["search", "red.", "--mode", "text", "--limit", "3", "--db-path", str(db_path)],
    )
    assert result.exit_code == 0, result.stdout
    # First result line starts with "1. ["
    assert "1. [" in result.stdout
    assert "open: file://" in result.stdout


def test_search_visual_via_cli(
    tmp_path: Path, fixture_video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = _build_ingested_db(tmp_path, fixture_video, monkeypatch)
    result = runner.invoke(
        app,
        ["search", "red", "--mode", "visual", "--limit", "2", "--db-path", str(db_path)],
    )
    assert result.exit_code == 0, result.stdout
    assert "1. [" in result.stdout


def test_search_multi_via_cli(
    tmp_path: Path, fixture_video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = _build_ingested_db(tmp_path, fixture_video, monkeypatch)
    result = runner.invoke(
        app,
        [
            "search",
            "anything",
            "--mode",
            "multi",
            "--visual-weight",
            "0.4",
            "--limit",
            "3",
            "--db-path",
            str(db_path),
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert "1. [" in result.stdout


def test_search_image_query_via_cli(
    tmp_path: Path, fixture_video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PIL import Image

    db_path = _build_ingested_db(tmp_path, fixture_video, monkeypatch)
    qimg = tmp_path / "q.jpg"
    Image.new("RGB", (32, 32), (255, 0, 0)).save(qimg, format="JPEG")
    result = runner.invoke(
        app,
        [
            "search",
            "",
            "--image",
            str(qimg),
            "--mode",
            "visual",
            "--limit",
            "2",
            "--db-path",
            str(db_path),
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert "1. [" in result.stdout


def test_search_unknown_mode_errors(
    tmp_path: Path, fixture_video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = _build_ingested_db(tmp_path, fixture_video, monkeypatch)
    result = runner.invoke(
        app,
        ["search", "x", "--mode", "bogus", "--db-path", str(db_path)],
    )
    assert result.exit_code == 2


def test_search_missing_db(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        ["search", "x", "--mode", "text", "--db-path", str(tmp_path / "nope")],
    )
    assert result.exit_code == 2
    assert "no database" in result.stderr


def test_ingest_model_mismatch_exits_2(
    tmp_path: Path, fixture_video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = _build_ingested_db(tmp_path, fixture_video, monkeypatch)
    src = tmp_path / "src"
    result = runner.invoke(
        app,
        [
            "ingest",
            str(src),
            "--db-path",
            str(db_path),
            "--text-embed-model",
            "different-model",
        ],
    )
    assert result.exit_code == 2
    assert "refusing to ingest" in result.stderr


def test_ingest_repeat_skips_and_broken_fails(
    tmp_path: Path, fixture_video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests._fakes import fake_text_embedder, fake_transcriber, fake_vision_embedder

    monkeypatch.setattr(cli_mod, "get_transcriber", lambda *a, **kw: fake_transcriber())
    monkeypatch.setattr(cli_mod, "get_text_embedder", lambda *a, **kw: fake_text_embedder())
    monkeypatch.setattr(cli_mod, "get_vision_embedder", lambda *a, **kw: fake_vision_embedder())

    src = tmp_path / "src"
    src.mkdir()
    shutil.copy(fixture_video, src / "good.mp4")
    db_path = tmp_path / "db"

    args = [
        "ingest",
        str(src),
        "--segment-by",
        "fixed",
        "--segment-seconds",
        "2",
        "--no-merge-short-tail",
        "--db-path",
        str(db_path),
    ]
    assert runner.invoke(app, args).exit_code == 0

    second = runner.invoke(app, args)
    assert second.exit_code == 0
    assert "skip" in second.stdout
    assert "skipped=1" in second.stdout

    (src / "broken.mp4").write_bytes(b"not a video")
    third = runner.invoke(app, args)
    assert third.exit_code == 2
    assert "FAILED" in third.stdout


def test_ingest_single_file_sets_basename_relative_path(
    tmp_path: Path, fixture_video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lance_video import store
    from tests._fakes import fake_text_embedder, fake_transcriber, fake_vision_embedder

    monkeypatch.setattr(cli_mod, "get_transcriber", lambda *a, **kw: fake_transcriber())
    monkeypatch.setattr(cli_mod, "get_text_embedder", lambda *a, **kw: fake_text_embedder())
    monkeypatch.setattr(cli_mod, "get_vision_embedder", lambda *a, **kw: fake_vision_embedder())

    single = tmp_path / "vid.mp4"
    shutil.copy(fixture_video, single)
    db_path = tmp_path / "db"
    res = runner.invoke(
        app,
        [
            "ingest",
            str(single),
            "--segment-by",
            "fixed",
            "--segment-seconds",
            "2",
            "--no-merge-short-tail",
            "--db-path",
            str(db_path),
        ],
    )
    assert res.exit_code == 0, res.stdout
    tables = store.ensure_tables(store.connect(db_path))
    row = store.get_video(tables, store.video_id_for_path(single))
    assert row is not None
    assert row["relative_path"] == "vid.mp4"


def test_search_validation_errors(
    tmp_path: Path, fixture_video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = _build_ingested_db(tmp_path, fixture_video, monkeypatch)

    r_text = runner.invoke(app, ["search", "", "--mode", "text", "--db-path", str(db_path)])
    assert r_text.exit_code == 2
    assert "text mode requires" in r_text.stderr

    r_vis = runner.invoke(app, ["search", "", "--mode", "visual", "--db-path", str(db_path)])
    assert r_vis.exit_code == 2
    assert "visual mode requires" in r_vis.stderr

    missing_img = tmp_path / "missing.jpg"
    r_img = runner.invoke(
        app,
        ["search", "", "--mode", "visual", "--image", str(missing_img), "--db-path", str(db_path)],
    )
    assert r_img.exit_code == 2
    assert "image not found" in r_img.stderr

    r_multi = runner.invoke(app, ["search", "", "--mode", "multi", "--db-path", str(db_path)])
    assert r_multi.exit_code == 2
    assert "multi mode requires" in r_multi.stderr


def test_search_no_results_and_snippet_formatting(
    tmp_path: Path, fixture_video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lance_video.search import SearchHit

    db_path = _build_ingested_db(tmp_path, fixture_video, monkeypatch)
    empty = runner.invoke(
        app,
        ["search", "red", "--mode", "visual", "--filter", "idx > 999", "--db-path", str(db_path)],
    )
    assert empty.exit_code == 0
    assert "no results" in empty.stdout

    fake_hits = [
        SearchHit(
            segment_id="v:000000",
            video_id="v",
            source_path="/v.mp4",
            relative_path="v.mp4",
            idx=0,
            start_s=0.0,
            end_s=2.0,
            text="a" * 140,
            score=0.9,
        ),
        SearchHit(
            segment_id="v:000001",
            video_id="v",
            source_path="/v.mp4",
            relative_path="v.mp4",
            idx=1,
            start_s=2.0,
            end_s=4.0,
            text="",
            score=0.5,
        ),
    ]
    monkeypatch.setattr(cli_mod.search, "search_visual", lambda *_a, **_kw: fake_hits)
    res = runner.invoke(app, ["search", "x", "--mode", "visual", "--db-path", str(db_path)])
    assert res.exit_code == 0
    assert ("a" * 117) + "..." in res.stdout
    assert '""' not in res.stdout


def test_info_unindexed_db_prints_none(tmp_path: Path) -> None:
    from lance_video import store

    db_path = tmp_path / "empty_db"
    store.ensure_tables(store.connect(db_path))
    result = runner.invoke(app, ["info", "--db-path", str(db_path)])
    assert result.exit_code == 0
    assert "(none)" in result.stdout


def test_reindex_missing_db(tmp_path: Path) -> None:
    result = runner.invoke(app, ["reindex", "--db-path", str(tmp_path / "nope")])
    assert result.exit_code == 2
    assert "no database" in result.stderr


def test_ui_command_forwards_args_to_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import lance_video.ui_app as ui_app

    calls: list[dict[str, object]] = []
    monkeypatch.setattr(ui_app, "launch", lambda **kw: calls.append(kw))
    db_path = tmp_path / "ui.db"
    res = runner.invoke(
        app,
        ["ui", "--db-path", str(db_path), "--host", "0.0.0.0", "--port", "9000", "--device", "cpu"],
    )
    assert res.exit_code == 0, res.stdout
    assert calls == [
        {"db_path": db_path, "host": "0.0.0.0", "port": 9000, "device": "cpu", "share": False}
    ]


def test_cli_preserves_remote_uri_db_path(
    tmp_path: Path, fixture_video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import lance_video.ui_app as ui_app
    from tests._fakes import fake_text_embedder, fake_transcriber, fake_vision_embedder

    uri = "s3://example-bucket/lance-video.db"
    connected: list[str] = []

    def _fake_connect(target: Path | str) -> object:
        connected.append(str(target))
        return object()

    monkeypatch.setattr(cli_mod.store, "connect", _fake_connect)
    monkeypatch.setattr(cli_mod.store, "ensure_tables", lambda _db: object())
    monkeypatch.setattr(
        cli_mod.search,
        "db_info",
        lambda _t, *, db_path=None: cli_mod.search.DBInfo(
            db_path=str(db_path),
            videos=0,
            segments=0,
            text_embed_model=None,
            vision_embed_model=None,
            segment_indexes=[],
        ),
    )
    monkeypatch.setattr(
        cli_mod.search,
        "ensure_indexes",
        lambda _t, *, replace=False: cli_mod.search.IndexStatus("ok", "skipped", "skipped"),
    )
    monkeypatch.setattr(cli_mod.store, "get_embedding_models", lambda _t: (None, None))
    monkeypatch.setattr(cli_mod.store, "assert_or_set_embedding_models", lambda *_a, **_kw: None)
    monkeypatch.setattr(cli_mod, "get_transcriber", lambda *a, **kw: fake_transcriber())
    monkeypatch.setattr(cli_mod, "get_text_embedder", lambda *a, **kw: fake_text_embedder())
    monkeypatch.setattr(cli_mod, "get_vision_embedder", lambda *a, **kw: fake_vision_embedder())
    monkeypatch.setattr(cli_mod.search, "search_text", lambda *_a, **_kw: [])
    monkeypatch.setattr(
        cli_mod.pipeline,
        "process_directory",
        lambda root, *_a, **_kw: cli_mod.pipeline.BatchResult(root=root),
    )
    ui_calls: list[object] = []
    monkeypatch.setattr(ui_app, "launch", lambda **kw: ui_calls.append(kw["db_path"]))

    assert runner.invoke(app, ["info", "--db-path", uri]).exit_code == 0
    assert runner.invoke(app, ["reindex", "--db-path", uri]).exit_code == 0
    assert runner.invoke(app, ["search", "hi", "--mode", "text", "--db-path", uri]).exit_code == 0
    assert runner.invoke(app, ["ingest", str(fixture_video), "--db-path", uri]).exit_code == 0
    assert runner.invoke(app, ["ui", "--db-path", uri]).exit_code == 0
    assert connected == [uri, uri, uri, uri]
    assert ui_calls == [uri]


def test_cli_validation_hardening(
    tmp_path: Path, fixture_video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PIL import Image

    db_path = _build_ingested_db(tmp_path, fixture_video, monkeypatch)
    qimg = tmp_path / "q.jpg"
    Image.new("RGB", (16, 16), (255, 0, 0)).save(qimg)
    adir = tmp_path / "adir"
    adir.mkdir()

    # Invalid ingest Config -> exit 2 (not uncaught ValidationError).
    r_seg = runner.invoke(
        app,
        [
            "ingest",
            str(fixture_video),
            "--segment-by",
            "fixed",
            "--segment-seconds",
            "0",
            "--db-path",
            str(db_path),
        ],
    )
    assert r_seg.exit_code == 2
    assert "invalid configuration" in r_seg.stderr

    r_dev_ing = runner.invoke(
        app, ["ingest", str(fixture_video), "--device", "tpu", "--db-path", str(db_path)]
    )
    assert r_dev_ing.exit_code == 2
    assert "invalid configuration" in r_dev_ing.stderr

    # Invalid search device.
    r_dev = runner.invoke(app, ["search", "hi", "--device", "tpu", "--db-path", str(db_path)])
    assert r_dev.exit_code == 2
    assert "unknown device" in r_dev.stderr

    # --image rejected in text and multi modes.
    for mode in ("text", "multi"):
        r = runner.invoke(
            app,
            ["search", "hi", "--mode", mode, "--image", str(qimg), "--db-path", str(db_path)],
        )
        assert r.exit_code == 2
        assert "only supported in visual mode" in r.stderr

    # Whitespace-only queries rejected.
    assert (
        runner.invoke(app, ["search", "   ", "--mode", "text", "--db-path", str(db_path)]).exit_code
        == 2
    )
    assert (
        runner.invoke(
            app, ["search", "   ", "--mode", "multi", "--db-path", str(db_path)]
        ).exit_code
        == 2
    )

    # visual rejects both query and --image, and rejects directory passed as --image.
    r_both = runner.invoke(
        app,
        ["search", "red", "--mode", "visual", "--image", str(qimg), "--db-path", str(db_path)],
    )
    assert r_both.exit_code == 2
    assert "not both" in r_both.stderr

    r_dir = runner.invoke(
        app,
        ["search", "", "--mode", "visual", "--image", str(adir), "--db-path", str(db_path)],
    )
    assert r_dir.exit_code == 2
    assert "image not found" in r_dir.stderr

    # Runtime/SQL filter error exits cleanly with code 2.
    r_sql = runner.invoke(
        app,
        ["search", "red", "--mode", "visual", "--filter", "1/0 = 1", "--db-path", str(db_path)],
    )
    assert r_sql.exit_code == 2
    assert "search failed" in r_sql.stderr


def test_mindmap_builds_once_then_reads_the_stored_one(
    tmp_path: Path, fixture_video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lance_video import store
    from tests._fakes import FakeVLM

    db_path = _build_ingested_db(tmp_path, fixture_video, monkeypatch)
    fake = FakeVLM([0])
    monkeypatch.setattr(cli_mod, "LocalVLM", lambda *_: fake)
    args = ["mindmap", "--db-path", str(db_path)]

    untitled = runner.invoke(app, args)
    assert untitled.exit_code == 2 and "semantic segmentation" in untitled.stderr

    tables = store.ensure_tables(store.connect(db_path))
    [video] = store.list_video_names(tables)
    topics = [store.Topic(f"Title {i}", "S") for i in range(5)]
    store.upsert_timeline(tables, store.Timeline(video.video_id, "semantic", [], [], topics))
    for _ in range(2):
        result = runner.invoke(app, args)
        assert result.exit_code == 0, result.output
        assert "Everything — All of it." in result.stdout
        assert "00:00:02–00:00:04  Title 1" in result.stdout
    assert len(fake.prompts) == 1
    assert runner.invoke(app, [*args, "--rebuild"]).exit_code == 0
    assert len(fake.prompts) == 2
    assert runner.invoke(app, ["mindmap", "nope", "--db-path", str(db_path)]).exit_code == 2
