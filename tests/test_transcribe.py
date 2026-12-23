from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from lance_video import transcribe as transcribe_mod
from lance_video.models import Transcript, TranscriptWord
from lance_video.transcribe import (
    TranscribeError,
    WhisperTranscriber,
    _decode_audio_ffmpeg,
    get_transcriber,
    map_text_to_window,
)


@dataclass
class _FakeWord:
    word: str
    start: float | None
    end: float | None


@dataclass
class _FakeSegment:
    words: list[_FakeWord]


@dataclass
class _FakeInfo:
    language: str = "en"


class _FakeModel:
    """Stands in for faster_whisper.WhisperModel; records arguments and returns
    a fixed transcript."""

    def __init__(self, segments: list[_FakeSegment], info: _FakeInfo) -> None:
        self._segments = segments
        self._info = info
        self.calls: list[dict[str, object]] = []

    def transcribe(self, audio: Any, **kwargs: object) -> tuple[list[_FakeSegment], _FakeInfo]:
        self.calls.append({"audio": audio, **kwargs})
        return self._segments, self._info


@pytest.fixture(autouse=True)
def _reset_cache() -> None:
    transcribe_mod._reset_cache_for_tests()
    yield
    transcribe_mod._reset_cache_for_tests()


def _install_fake(
    monkeypatch: pytest.MonkeyPatch,
    segments: list[_FakeSegment] | None = None,
    info: _FakeInfo | None = None,
    *,
    decoded_audio: np.ndarray | None = None,
    stub_decode: bool = True,
) -> list[_FakeModel]:
    """Patch `_load_model` (and optionally `_decode_audio_ffmpeg`) to return a
    fresh fake on each call and record every instantiation in the returned list."""
    instances: list[_FakeModel] = []

    def _factory(model_name: str, device: str, compute_type: str) -> _FakeModel:
        m = _FakeModel(segments or [], info or _FakeInfo())
        instances.append(m)
        return m

    monkeypatch.setattr(transcribe_mod, "_load_model", _factory)
    if stub_decode:
        sample = decoded_audio if decoded_audio is not None else np.zeros(16_000, dtype=np.float32)
        monkeypatch.setattr(
            transcribe_mod,
            "_decode_audio_ffmpeg",
            lambda _path, *, sample_rate=16_000: sample,
        )
    return instances


def test_transcribe_returns_words(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    segments = [
        _FakeSegment(
            words=[
                _FakeWord(word="hello", start=0.0, end=0.5),
                _FakeWord(word="world.", start=0.5, end=1.0),
            ]
        )
    ]
    _install_fake(monkeypatch, segments, _FakeInfo(language="en"))

    media = tmp_path / "input.mp4"
    media.write_bytes(b"fake")

    transcriber = get_transcriber()
    result = transcriber.transcribe(media)

    assert [w.word for w in result.words] == ["hello", "world."]
    assert result.words[1].is_sentence_end
    assert result.language == "en"
    assert result.full_text == "hello world."


def test_transcribe_filters_words_with_missing_timestamps(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    segments = [
        _FakeSegment(
            words=[
                _FakeWord(word="good", start=0.0, end=0.5),
                _FakeWord(word="dropped", start=None, end=1.0),
                _FakeWord(word="alsogood", start=1.0, end=1.5),
            ]
        )
    ]
    _install_fake(monkeypatch, segments)
    media = tmp_path / "input.mp4"
    media.write_bytes(b"fake")

    result = get_transcriber().transcribe(media)
    assert [w.word for w in result.words] == ["good", "alsogood"]


def test_transcribe_clamps_negative_and_inverted_timestamps(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    segments = [
        _FakeSegment(
            words=[
                _FakeWord(word="neg", start=-0.5, end=0.4),
                _FakeWord(word="inv", start=2.0, end=1.5),
            ]
        )
    ]
    _install_fake(monkeypatch, segments)
    media = tmp_path / "input.mp4"
    media.write_bytes(b"fake")

    result = get_transcriber().transcribe(media)
    assert [(w.word, w.start, w.end) for w in result.words] == [
        ("neg", 0.0, 0.4),
        ("inv", 2.0, 2.0),
    ]


def test_transcribe_missing_file_raises(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _install_fake(monkeypatch)
    with pytest.raises(FileNotFoundError):
        get_transcriber().transcribe(tmp_path / "nope.mp4")


def test_get_transcriber_caches_by_key(monkeypatch: pytest.MonkeyPatch) -> None:
    instances = _install_fake(monkeypatch)

    t1 = get_transcriber("small.en", "cpu", "int8")
    t2 = get_transcriber("small.en", "cpu", "int8")
    assert t1 is t2
    assert len(instances) == 1


def test_get_transcriber_distinct_keys_distinct_instances(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    instances = _install_fake(monkeypatch)

    a = get_transcriber("small.en", "cpu", "int8")
    b = get_transcriber("small.en", "cuda", "int8")
    c = get_transcriber("medium.en", "cpu", "int8")
    d = get_transcriber("small.en", "cpu", "float16")

    assert len({id(a), id(b), id(c), id(d)}) == 4
    assert len(instances) == 4


def test_passes_word_timestamps_kwarg(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    instances = _install_fake(monkeypatch)
    media = tmp_path / "input.mp4"
    media.write_bytes(b"fake")
    get_transcriber().transcribe(media, language="en")

    assert len(instances) == 1
    [call] = instances[0].calls
    assert call["word_timestamps"] is True
    assert call["language"] == "en"
    assert isinstance(call["audio"], np.ndarray)
    assert call["audio"].dtype == np.float32


def test_transcriber_remembers_config(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake(monkeypatch)
    t = get_transcriber("medium.en", "cpu", "int8")
    assert isinstance(t, WhisperTranscriber)
    assert t.model_name == "medium.en"
    assert t.device == "cpu"
    assert t.compute_type == "int8"


def test_get_transcriber_maps_mps_to_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    instances = _install_fake(monkeypatch)
    t_mps = get_transcriber("small.en", "mps", "int8")
    t_cpu = get_transcriber("small.en", "cpu", "int8")
    assert t_mps is t_cpu
    assert t_mps.device == "cpu"
    assert len(instances) == 1


def test_decode_audio_ffmpeg_fixture_video(fixture_video: Path) -> None:
    audio = _decode_audio_ffmpeg(fixture_video)
    assert audio is not None
    assert audio.dtype == np.float32
    # 10s fixture at 16 kHz should decode to ~160,000 samples.
    assert 150_000 <= audio.size <= 170_000


def test_transcribe_silent_video_returns_empty_without_calling_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    silent = tmp_path / "silent.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=160x120:r=30:d=2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(silent),
        ],
        check=True,
    )
    instances = _install_fake(monkeypatch, stub_decode=False)
    result = get_transcriber().transcribe(silent)
    assert result == Transcript(words=[], language=None)
    assert instances[0].calls == []


def test_decode_audio_ffmpeg_preserves_delayed_audio_offset(tmp_path: Path) -> None:
    delayed = tmp_path / "delayed.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=160x120:r=30:d=6",
            "-itsoffset",
            "2.0",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=16000:duration=4",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(delayed),
        ],
        check=True,
    )
    audio = _decode_audio_ffmpeg(delayed)
    assert audio is not None
    rms_0_1 = float(np.sqrt(np.mean(audio[:16_000] ** 2)))
    rms_2_3 = float(np.sqrt(np.mean(audio[32_000:48_000] ** 2)))
    assert rms_0_1 < 1e-3
    assert rms_2_3 > 0.01


def test_decode_audio_ffmpeg_errors_and_empty_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(b"not a video")
    with pytest.raises(TranscribeError, match="ffprobe failed"):
        _decode_audio_ffmpeg(corrupt)

    # Empty decoded stdout returns None cleanly.
    monkeypatch.setattr(transcribe_mod, "_has_audio_stream", lambda _p: True)
    monkeypatch.setattr(
        transcribe_mod.subprocess,
        "run",
        lambda *_a, **_kw: subprocess.CompletedProcess([], 0, stdout=b"", stderr=b""),
    )
    assert _decode_audio_ffmpeg(corrupt) is None

    # Non-zero ffmpeg exit raises TranscribeError.
    monkeypatch.setattr(
        transcribe_mod.subprocess,
        "run",
        lambda *_a, **_kw: subprocess.CompletedProcess([], 1, stdout=b"", stderr=b"boom"),
    )
    with pytest.raises(TranscribeError, match="ffmpeg audio decode failed"):
        _decode_audio_ffmpeg(corrupt)


def test_transcribe_missing_ffmpeg_or_ffprobe_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(transcribe_mod.shutil, "which", lambda _cmd: None)
    with pytest.raises(TranscribeError, match="ffmpeg not found"):
        transcribe_mod._ffmpeg_path()
    with pytest.raises(TranscribeError, match="ffprobe not found"):
        transcribe_mod._ffprobe_path()


def test_map_text_to_window_zero_duration_words() -> None:
    tr = Transcript(
        words=[
            TranscriptWord(word="start", start=0.0, end=0.0),
            TranscriptWord(word="boundary", start=10.0, end=10.0),
            TranscriptWord(word="normal", start=10.2, end=10.5),
        ]
    )
    assert map_text_to_window(tr, 0.0, 10.0) == "start"
    assert map_text_to_window(tr, 10.0, 20.0) == "boundary normal"


def test_get_transcriber_rejects_unknown_device() -> None:
    with pytest.raises(ValueError, match="unknown device"):
        get_transcriber("small.en", device="tpu")


def test_transcribe_cancel_event_stops_after_decode_and_between_segments(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import threading

    from lance_video.models import IngestCancelled

    media = tmp_path / "sample.mp4"
    media.write_bytes(b"placeholder")
    instances = _install_fake(monkeypatch, stub_decode=True)
    transcriber = get_transcriber()

    ev = threading.Event()
    ev.set()
    with pytest.raises(IngestCancelled):
        transcriber.transcribe(media, cancel_event=ev)
    assert instances[0].calls == []

    # Cancel raised between segment yields.
    ev2 = threading.Event()

    def _two_segs(_audio: Any, **_kwargs: object) -> tuple[Any, _FakeInfo]:
        def _gen() -> Any:
            yield _FakeSegment([_FakeWord("first", 0.0, 0.5)])
            ev2.set()
            yield _FakeSegment([_FakeWord("second", 0.5, 1.0)])

        return _gen(), _FakeInfo()

    monkeypatch.setattr(instances[0], "transcribe", _two_segs)
    with pytest.raises(IngestCancelled):
        transcriber.transcribe(media, cancel_event=ev2)
