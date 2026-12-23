from __future__ import annotations

import itertools
import random

import pytest

from lance_video import semantic_segmenter
from lance_video.models import IngestCancelled, TranscriptWord
from lance_video.semantic_segmenter import (
    Moment,
    Part,
    describe_pictures,
    find_moments,
    picture_times,
    semantic_parts,
)
from lance_video.shots import ShotChange
from tests._fakes import FakeVLM


def _say(text: str, start: float, *, word_s: float = 0.5) -> list[TranscriptWord]:
    return [
        TranscriptWord(word=w, start=start + i * word_s, end=start + (i + 1) * word_s)
        for i, w in enumerate(text.split())
    ]


def _moments(n: int) -> list[Moment]:
    return [Moment(float(i), f"Sentence {i}.") for i in range(n)]


def test_each_sentence_is_a_moment() -> None:
    words = _say("Hello there everyone. Welcome to the talk.", 0.0)
    assert [m.text for m in find_moments(4.0, words, [])] == [
        "Hello there everyone.",
        "Welcome to the talk.",
    ]


def test_long_pause_separates_unpunctuated_speech() -> None:
    words = _say("first thing", 0.0) + _say("second thing", 3.0)
    moments = find_moments(4.0, words, [])
    assert [m.text for m in moments] == ["first thing", "second thing"]
    assert 1.0 < moments[1].start_s < 3.0  # in the pause, clear of both


def test_moment_starts_on_the_shot_change_inside_a_pause() -> None:
    words = _say("One is done.", 0.0) + _say("Now for two.", 3.0)
    moments = find_moments(5.0, words, [ShotChange(2.2, 0.4)], ["a door", "a car"])
    assert moments[1] == Moment(2.2, "Now for two.", True, "a car")


def test_shot_change_just_before_speech_keeps_the_words() -> None:
    moments = find_moments(11.0, _say("Now for two.", 9.0), [ShotChange(8.9, 0.4)], ["door", "car"])
    assert moments == [Moment(0.0, "", True, "door"), Moment(8.9, "Now for two.", True, "car")]


def test_shot_change_mid_sentence_is_noted_but_not_a_cut() -> None:
    words = _say("This is one long sentence.", 0.0)
    [moment] = find_moments(2.5, words, [ShotChange(1.2, 0.4)], ["a door", "a car"])
    assert moment.picture == "a door; then a car"


def test_wordless_shots_are_moments() -> None:
    words = _say("Run!", 0.0) + _say("We made it.", 20.0)
    moments = find_moments(22.0, words, [ShotChange(8.0, 0.4), ShotChange(14.0, 0.4)])
    assert [(m.start_s, m.text) for m in moments] == [
        (0.0, "Run!"),
        (0.75, ""),
        (8.0, ""),
        (14.0, ""),
        (19.75, "We made it."),
    ]


def test_silent_static_video_is_one_part_without_asking() -> None:
    vlm = FakeVLM([])
    moments = find_moments(60.0, [], [])
    assert semantic_parts(vlm, 60.0, moments) == [Part(0.0, 60.0)]
    assert vlm.prompts == []


@pytest.mark.parametrize("duration", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_duration_gives_nothing(duration: float) -> None:
    assert semantic_parts(FakeVLM([]), duration, find_moments(duration, [], [])) == []


def test_moments_never_split_a_word() -> None:
    for seed in range(300):
        rng = random.Random(seed)
        words, t = [], rng.choice([0.0, 0.3, 9.0])
        for _ in range(rng.randrange(60)):
            end = t + rng.uniform(0.05, 0.6)
            words.append(TranscriptWord(word=rng.choice(["a", "b."]), start=t, end=end))
            t = end + rng.choice([0.0, 0.0, 0.2, 1.5, 9.0])
        duration = t + rng.uniform(0.1, 12)
        shots = [ShotChange(x, 0.3) for x in sorted(rng.uniform(0, duration) for _ in range(12))]
        moments = find_moments(duration, words, shots)
        starts = [m.start_s for m in moments]
        assert starts[0] == 0.0
        assert starts == sorted(set(starts)) and starts[-1] < duration
        assert not any(w.start < s - 1e-9 and s + 1e-9 < w.end for s in starts for w in words)
        assert " ".join(m.text for m in moments).split() == [w.word for w in words]
        assert sum(m.picture_changes for m in moments) <= len(shots) + 1


def test_parts_follow_the_model_whatever_their_length() -> None:
    parts = semantic_parts(FakeVLM([0, 2, 90]), 100.0, _moments(100))
    assert parts == [
        Part(0.0, 2.0, "T0", "S0"),
        Part(2.0, 90.0, "T2", "S2"),
        Part(90.0, 100.0, "T90", "S90"),
    ]


def test_first_part_always_starts_at_zero() -> None:
    parts = semantic_parts(FakeVLM([3, 6]), 10.0, _moments(10))
    assert [p.start_s for p in parts] == [0.0, 6.0]


def test_batches_leave_no_trace_in_the_cuts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(semantic_segmenter, "_BATCH_CHARS", 200)
    vlm = FakeVLM([0, 4, 9, 15, 21])
    parts = semantic_parts(vlm, 30.0, _moments(30))
    assert len(vlm.prompts) > 2
    assert [p.start_s for p in parts] == [0.0, 4.0, 9.0, 15.0, 21.0]


def test_part_longer_than_a_batch_still_finishes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(semantic_segmenter, "_BATCH_CHARS", 200)
    parts = semantic_parts(FakeVLM([0]), 30.0, _moments(30))
    assert parts[0].start_s == 0.0 and parts[-1].end_s == 30.0
    assert all(a.end_s == b.start_s for a, b in itertools.pairwise(parts))


def test_cancel_between_requests() -> None:
    def cancel() -> None:
        raise IngestCancelled("stop")

    vlm = FakeVLM([0])
    with pytest.raises(IngestCancelled):
        semantic_parts(vlm, 5.0, _moments(5), check_cancelled=cancel)
    with pytest.raises(IngestCancelled):
        describe_pictures(vlm, [b"x"], check_cancelled=cancel)
    assert vlm.prompts == []


def test_picture_times_stay_inside_their_shot() -> None:
    shots = [ShotChange(10.0, 0.4), ShotChange(11.0, 0.4)]
    assert picture_times(20.0, shots) == [1.0, 10.5, 12.0]


def test_pictures_are_described_in_order_across_requests() -> None:
    vlm = FakeVLM([])
    assert describe_pictures(vlm, [b"x" * n for n in range(1, 9)]) == [
        f"picture {n}" for n in range(1, 9)
    ]
    assert len(vlm.prompts) == 2
