from __future__ import annotations

import io
import shutil
import threading
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import gradio as gr
import pytest
from PIL import Image
from typer.testing import CliRunner

from lance_video import cli as cli_mod
from lance_video import scene_cards, store, ui_app
from lance_video.scene_cards import CardAnswer, find_work, make_cards, searchable_text
from lance_video.store import StoreTables, Topic
from lance_video.vlm import LocalVLM, VLMError
from tests._fakes import fake_text_embedder, fake_transcriber, fake_vision_embedder

runner = CliRunner()


def _handler(demo: Any, name: str) -> Any:
    return next(fn.fn for fn in demo.fns.values() if fn.name == name)


_ANSWER: dict[str, Any] = {
    "description": "Bars fill the screen.",
    "kind": "slide or screen",
    "place": "Slide",
    "setting": "unclear",
    "time_of_day": "unclear",
    "mood": "calm",
    "people": [],
    "actions": ["none"],
    "objects": ["bars", " bars "],
    "topics": ["color"],
    "screen_text": ["Total $4,275"],
}


class _CardVLM(LocalVLM):
    """Answers every question with `_ANSWER`, except the calls numbered in `bad`."""

    prompts: list[str]
    pictures: list[list[bytes]]
    bad: set[int]
    down: bool

    def __init__(self, bad: tuple[int, ...] = ()) -> None:
        super().__init__(model="fake-vlm")
        for name, value in (("prompts", []), ("pictures", []), ("bad", set(bad)), ("down", False)):
            object.__setattr__(self, name, value)

    def check(self, *_: Any) -> None:
        if self.down:
            raise VLMError("server is gone")

    def ask(self, prompt: str, schema: Any, *, images: Any = (), **_: Any) -> Any:
        self.prompts.append(prompt)
        self.pictures.append(list(images))
        if len(self.prompts) in self.bad:
            raise VLMError("reply was cut off")
        return schema.model_validate(_ANSWER)


@pytest.fixture
def db_path(tmp_path: Path, fixture_video: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The 10 s fixture video, ingested as five 2 s segments."""
    monkeypatch.setattr(cli_mod, "get_transcriber", lambda *a, **kw: fake_transcriber())
    monkeypatch.setattr(cli_mod, "get_text_embedder", lambda *a, **kw: fake_text_embedder())
    monkeypatch.setattr(cli_mod, "get_vision_embedder", lambda *a, **kw: fake_vision_embedder())
    shutil.copy(fixture_video, tmp_path / "vid.mp4")
    path = tmp_path / "db"
    _ingest(tmp_path, path)
    return path


def _ingest(folder: Path, db_path: Path, *extra: str) -> None:
    args = ["ingest", str(folder / "vid.mp4"), "--segment-by", "fixed", "--segment-seconds", "2"]
    args += ["--no-merge-short-tail", "--frame-max-long-edge", "128", "--db-path", str(db_path)]
    result = runner.invoke(cli_mod.app, [*args, *extra])
    assert result.exit_code == 0, result.output


def _open(db_path: Path) -> tuple[StoreTables, str]:
    tables = store.ensure_tables(store.connect(db_path))
    [video] = store.list_video_names(tables)
    return tables, video.video_id


def _make(tables: StoreTables, vlm: LocalVLM, vid: str) -> list[scene_cards.CardResult]:
    return list(make_cards(tables, vlm, fake_text_embedder(), find_work(tables, vid)))


def test_cards_are_stored_per_segment(db_path: Path) -> None:
    tables, vid = _open(db_path)
    topics = [Topic(f"Title {i}", "Summary.") for i in range(5)]
    store.upsert_timeline(tables, store.Timeline(vid, "semantic", [], [], topics))
    vlm = _CardVLM()
    results = _make(tables, vlm, vid)

    cards = store.get_scene_cards(tables, vid)
    assert [c.idx for c in cards] == [0, 1, 2, 3, 4]
    assert [r.card.segment_id for r in results if r.card] == [c.segment_id for c in cards]
    card = cards[1]
    assert (card.model, card.prompt_version) == ("fake-vlm", scene_cards.PROMPT_VERSION)
    assert card.place == "unclear" and card.actions == [] and card.objects == ["bars"]
    assert card.text.startswith("Title 1. Summary. Bars fill the screen.")
    [expected] = fake_text_embedder().encode_documents([card.text])
    assert card.text_embedding == pytest.approx(expected.tolist())
    # The model must not see the title, whose mistakes it would repeat.
    assert "green." in vlm.prompts[1] and "Title" not in "".join(vlm.prompts)


def test_a_failed_segment_is_skipped_and_retried_later(db_path: Path) -> None:
    tables, vid = _open(db_path)
    results = _make(tables, _CardVLM(bad=(2,)), vid)
    assert [r.error for r in results] == ["", "reply was cut off", "", "", ""]
    assert [s["idx"] for s in find_work(tables, vid).segments] == [1]
    assert len(find_work(tables, vid, rebuild=True).segments) == 5


def test_stops_when_the_server_is_gone(db_path: Path) -> None:
    tables, vid = _open(db_path)
    vlm = _CardVLM(bad=(3,))
    object.__setattr__(vlm, "down", True)
    with pytest.raises(VLMError, match="server is gone"):
        _make(tables, vlm, vid)
    assert [c.idx for c in store.get_scene_cards(tables, vid)] == [0, 1]


def test_cards_from_older_instructions_are_redone(
    db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tables, vid = _open(db_path)
    _make(tables, _CardVLM(), vid)
    assert find_work(tables, vid).segments == []
    monkeypatch.setattr(scene_cards, "PROMPT_VERSION", scene_cards.PROMPT_VERSION + 1)
    assert len(_make(tables, _CardVLM(), vid)) == 5
    assert tables.scene_cards.count_rows() == 5


def test_reingest_and_delete_remove_cards(db_path: Path, tmp_path: Path) -> None:
    tables, vid = _open(db_path)
    _make(tables, _CardVLM(), vid)
    _ingest(tmp_path, db_path, "--force")
    tables, vid = _open(db_path)
    assert tables.scene_cards.count_rows() == 0
    _make(tables, _CardVLM(), vid)
    store.delete_video(tables, vid)
    assert tables.scene_cards.count_rows() == 0


def test_stops_if_another_process_reingests_the_video(db_path: Path) -> None:
    tables, vid = _open(db_path)
    work = find_work(tables, vid)
    results = make_cards(tables, _CardVLM(), fake_text_embedder(), work)
    next(results)
    other, _ = _open(db_path)
    values = {"ingested_at": datetime.now(UTC)}
    other.videos.update(where=f"video_id = '{vid}'", values=values)
    with pytest.raises(ValueError, match="ingested again"):
        next(results)
    # Also when that happens before the first card, such as while the model loads.
    with pytest.raises(ValueError, match="ingested again"):
        next(make_cards(tables, _CardVLM(), fake_text_embedder(), work))


def test_pictures_come_from_the_file_or_else_the_store(
    db_path: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    tables, vid = _open(db_path)
    from_file, stored = _CardVLM(), _CardVLM()
    _make(tables, from_file, vid)
    assert not caplog.records
    (tmp_path / "vid.mp4").unlink()
    tables.scene_cards.delete("true")
    _make(tables, stored, vid)
    assert "using the smaller frames" in caplog.text
    for vlm, small in ((from_file, False), (stored, True)):
        assert all(vlm.pictures)
        width = Image.open(io.BytesIO(vlm.pictures[0][0])).width
        assert (width <= 128) is small


def test_searchable_text_leaves_out_unclear() -> None:
    answer = CardAnswer.model_validate({**_ANSWER, "place": "unclear"})
    text = searchable_text(answer, None)
    assert "unclear" not in text
    assert "slide or screen, calm" in text and "Total $4,275" in text


def test_prompt_lists_every_option() -> None:
    for choices in (scene_cards.Kind, scene_cards.Setting, scene_cards.TimeOfDay, scene_cards.Mood):
        assert scene_cards._options(choices) in scene_cards._PROMPT


def test_analyze_command_resumes_and_rebuilds(
    db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _CardVLM(bad=(2,))
    monkeypatch.setattr(cli_mod, "LocalVLM", lambda *_: fake)
    args = ["analyze", "--db-path", str(db_path)]

    first = runner.invoke(cli_mod.app, args)
    assert first.exit_code == 1, first.output
    assert "[2/5] (0s) 00:00:02–00:00:04  FAILED: reply was cut off" in first.output
    assert "4 cards made" in first.output

    second = runner.invoke(cli_mod.app, args)
    assert second.exit_code == 0 and "[1/1]" in second.output
    assert len(fake.prompts) == 6
    assert "already has a card" in runner.invoke(cli_mod.app, args).output
    assert len(fake.prompts) == 6
    assert runner.invoke(cli_mod.app, [*args, "--rebuild"]).exit_code == 0
    assert len(fake.prompts) == 11
    assert "cards:    5" in runner.invoke(cli_mod.app, ["info", "--db-path", str(db_path)]).output
    assert runner.invoke(cli_mod.app, ["analyze", "nope", *args[1:]]).exit_code == 2


def test_search_command_filters_on_cards(db_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    args = ["search", "red", "--db-path", str(db_path)]
    none_yet = runner.invoke(cli_mod.app, [*args, "--mood", "calm"])
    assert none_yet.exit_code == 0 and "run lance-video analyze first" in none_yet.output

    fake = _CardVLM()
    monkeypatch.setattr(cli_mod, "LocalVLM", lambda *_: fake)
    assert runner.invoke(cli_mod.app, ["analyze", "--db-path", str(db_path)]).exit_code == 0
    calm = runner.invoke(cli_mod.app, [*args, "--mood", "calm"])
    assert calm.output.count("seen: Bars fill the screen.") == 5
    assert "no results" in runner.invoke(cli_mod.app, [*args, "--mood", "sad"]).output
    wrong = runner.invoke(cli_mod.app, [*args, "--mood", "scary"])
    assert wrong.exit_code == 2 and "neutral | tense | frightening" in wrong.output


def test_a_segment_without_pictures_is_not_described(
    db_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tables, vid = _open(db_path)
    (tmp_path / "vid.mp4").unlink()
    monkeypatch.setattr(store, "read_video_keyframes", lambda *_: [])
    vlm = _CardVLM()
    assert all("no pictures" in r.error for r in _make(tables, vlm, vid))
    assert vlm.prompts == [] and tables.scene_cards.count_rows() == 0


@pytest.mark.parametrize(
    ("place", "stored"), [(" Unclear ", "unclear"), ("N/A", "unclear"), (" cellar ", "cellar")]
)
def test_place_is_tidied(monkeypatch: pytest.MonkeyPatch, place: str, stored: str) -> None:
    monkeypatch.setitem(_ANSWER, "place", place)
    assert scene_cards.describe_segment(_CardVLM(), "", [b"jpeg"]).place == stored


# -- web app ------------------------------------------------------------------


@pytest.fixture
def ctx(db_path: Path) -> ui_app.AppContext:
    tables, _ = _open(db_path)
    return ui_app.AppContext(db_path, tables, fake_text_embedder(), fake_vision_embedder())


def test_analyze_streams_progress_and_continues(
    ctx: ui_app.AppContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _CardVLM(bad=(2,))
    monkeypatch.setattr(ui_app, "LocalVLM", lambda *_: fake)
    updates = list(ui_app.run_analyze_streaming(ctx))
    fractions = [u.fraction for u in updates]
    assert fractions == sorted(fractions) and fractions[-1] == 1.0
    assert "[1/5] 00:00:00–00:00:02  Bars fill the screen." in updates[-1].log
    assert "done: 4 cards made, 1 failed" in updates[-1].log
    assert "waiting" not in updates[-1].log
    [video] = ui_app.list_videos(ctx.tables)
    assert (video.segments, video.cards) == (5, 4)
    assert "cards_text_idx" in str(ctx.tables.scene_cards.list_indices())

    assert "1 card made" in list(ui_app.run_analyze_streaming(ctx, video.video_id))[-1].log
    assert "already has a card" in list(ui_app.run_analyze_streaming(ctx))[-1].log
    assert len(fake.prompts) == 6
    list(ui_app.run_analyze_streaming(ctx, rebuild=True))
    assert len(fake.prompts) == 11
    assert list(ui_app.run_analyze_streaming(ctx, "nope"))[-1].log == "no videos to analyze"


def test_cancelling_or_closing_keeps_finished_cards(
    ctx: ui_app.AppContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ui_app, "LocalVLM", lambda *_: _CardVLM())
    cancel = threading.Event()
    log = ""
    for update in ui_app.run_analyze_streaming(ctx, cancel_event=cancel):
        log = update.log
        if "[2/5]" in log:
            cancel.set()
    assert "cancelled: 2 cards made" in log and "Analyze again to continue" in log
    assert ctx.tables.scene_cards.count_rows() == 2

    closed = ui_app.run_analyze_streaming(ctx)
    assert any("[1/3]" in update.log for update in closed)  # stops early, as a closed page does
    closed.close()  # type: ignore[attr-defined]
    assert ctx.tables.scene_cards.count_rows() == 3


def test_analyze_reports_problems(ctx: ui_app.AppContext, monkeypatch: pytest.MonkeyPatch) -> None:
    down = _CardVLM()
    object.__setattr__(down, "down", True)
    monkeypatch.setattr(ui_app, "LocalVLM", lambda *_: down)
    assert "server is gone\nstopped: 0 cards" in list(ui_app.run_analyze_streaming(ctx))[-1].log

    monkeypatch.setattr(ui_app, "LocalVLM", lambda *_: _CardVLM())
    updates = ui_app.run_analyze_streaming(ctx)
    for update in updates:
        if "[1/5]" in update.log:
            ctx.tables.videos.update(values={"ingested_at": datetime.now(UTC)})
            break
    rest = list(updates)
    assert "skipped: the video was removed or ingested again" in rest[-1].log


def test_analyze_buttons(ctx: ui_app.AppContext, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ui_app, "LocalVLM", lambda *_: _CardVLM())
    demo = ui_app.build_app(ctx)
    with pytest.raises(gr.Error, match="Click a video"):
        next(_handler(demo, "_on_analyze_selected")("", False, "", ""))
    [video] = ui_app.list_videos(ctx.tables)
    updates = list(_handler(demo, "_on_analyze_selected")(video.video_id, False, "", ""))
    assert updates[-1][0] == 100 and "5 cards made" in updates[-1][1]
    assert "already has" in list(_handler(demo, "_on_analyze_all")(False, "", ""))[-1][1]
    stats, rows = _handler(demo, "_refresh_counts")()
    assert "scene cards: **5**" in stats and 5 in rows[0]
    _handler(demo, "_on_cancel_analyze")()


def test_cards_show_next_to_the_player_and_filter(
    ctx: ui_app.AppContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    demo = ui_app.build_app(ctx)
    search = _handler(demo, "_on_search")
    warned: list[str] = []
    monkeypatch.setattr(gr, "Warning", warned.append)
    assert search("red", "text", None, 10, "", 0.4, "", "calm")[0] == []
    assert "no scene cards" in warned.pop()

    monkeypatch.setattr(ui_app, "LocalVLM", lambda *_: _CardVLM())
    list(ui_app.run_analyze_streaming(ctx))
    for mode in ui_app.ALLOWED_MODES:
        assert len(search("red", mode, None, 10, "", 0.4, "", "calm", "", "", "")[0]) == 5
        assert search("red", mode, None, 10, "", 0.4, "credits", "", "", "", "")[0] == []
    assert warned == []

    _, hits = search("red", "text", None, 10, "", 0.4)
    picked = gr.SelectData(None, {"index": [0, 0], "value": None})
    _, details = _handler(demo, "_on_select")(hits, picked)
    assert "Bars fill the screen." in details and "- **On screen:** Total $4,275" in details
    [video] = ui_app.list_videos(ctx.tables)
    row = gr.SelectData(None, {"index": [0, 0], "value": None, "row_value": [0]})
    assert "What is seen" in _handler(demo, "_on_segment_select")(video.video_id, row)[2]


def test_card_text_is_not_formatted(db_path: Path) -> None:
    tables, vid = _open(db_path)
    _make(tables, _CardVLM(), vid)
    [card, *_] = store.get_scene_cards(tables, vid)
    shown = ui_app.card_markdown(replace(card, screen_text=["$ _", "<b>*x*</b>"], people=[]))
    assert r"$ \_ / \<b\>\*x\*\</b\>" in shown
    assert "People" not in shown and "unclear" not in shown
    assert ui_app.card_markdown(None) == ""
