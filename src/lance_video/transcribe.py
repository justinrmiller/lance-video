from __future__ import annotations

import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from lance_video.device import VALID_DEVICES
from lance_video.models import IngestCancelled, Transcript, TranscriptWord


class TranscribeError(RuntimeError):
    pass


class _WhisperWord(Protocol):
    word: str
    start: float
    end: float


class _WhisperSegment(Protocol):
    words: list[_WhisperWord] | None


def _ffmpeg_path() -> str:
    path = shutil.which("ffmpeg")
    if not path:
        raise TranscribeError(
            "ffmpeg not found on PATH; install ffmpeg (e.g. `brew install ffmpeg`)"
        )
    return path


def _ffprobe_path() -> str:
    path = shutil.which("ffprobe")
    if not path:
        raise TranscribeError(
            "ffprobe not found on PATH; install ffmpeg (e.g. `brew install ffmpeg`)"
        )
    return path


def _has_audio_stream(path: Path) -> bool:
    cmd = [
        _ffprobe_path(),
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=index",
        "-of",
        "csv=p=0",
        str(path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise TranscribeError(f"ffprobe failed for {path}: {result.stderr.strip()}")
    return bool(result.stdout.strip())


def _decode_audio_ffmpeg(path: Path, *, sample_rate: int = 16_000) -> np.ndarray | None:
    """Decode the first audio track to 16 kHz mono float32 aligned to video t=0.

    Using ffmpeg directly avoids `faster-whisper` 1.2.1 calling `av.open(...,
    metadata_errors="ignore")`, which raises `TypeError` on PyAV 19.x.
    `aresample=async=1:first_pts=0` preserves leading silence on delayed audio
    tracks without injecting artificial silence into shared-offset streams
    like MPEG-TS.
    """
    if not _has_audio_stream(path):
        return None

    cmd = [
        _ffmpeg_path(),
        "-nostdin",
        "-loglevel",
        "error",
        "-i",
        str(path),
        "-vn",
        "-map",
        "0:a:0",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-af",
        "aresample=async=1:first_pts=0",
        "-f",
        "f32le",
        "pipe:1",
    ]
    result = subprocess.run(cmd, capture_output=True, check=False)
    if result.returncode != 0:
        raise TranscribeError(
            f"ffmpeg audio decode failed for {path}: "
            f"{result.stderr.decode(errors='replace').strip()}"
        )
    if not result.stdout:
        return None
    return np.frombuffer(result.stdout, dtype=np.float32).copy()


def _load_model(model_name: str, device: str, compute_type: str) -> Any:
    # Imported lazily so importing lance_video.transcribe doesn't drag faster-whisper into every
    # process (the CLI and UI both import the package; model load cost is unwanted at import time).
    from faster_whisper import WhisperModel

    return WhisperModel(model_name, device=device, compute_type=compute_type)


class WhisperTranscriber:
    """Thin wrapper around faster_whisper.WhisperModel.

    The underlying model is loaded once per (model_name, device, compute_type)
    triple via `get_transcriber`; instances of this class are cheap value
    objects that hold a reference to a shared model.
    """

    def __init__(self, model_name: str, device: str, compute_type: str, model: Any) -> None:
        self.model_name = model_name
        self.device = device
        self.compute_type = compute_type
        self._model = model

    def transcribe(
        self,
        path: Path,
        *,
        language: str | None = None,
        cancel_event: threading.Event | None = None,
    ) -> Transcript:
        if not path.exists():
            raise FileNotFoundError(path)

        audio = _decode_audio_ffmpeg(path)
        if cancel_event is not None and cancel_event.is_set():
            raise IngestCancelled("ingest cancelled")
        if audio is None or audio.size == 0:
            return Transcript(words=[], language=None)

        segments_iter, info = self._model.transcribe(
            audio,
            word_timestamps=True,
            language=language,
        )

        words: list[TranscriptWord] = []
        for seg in segments_iter:
            if cancel_event is not None and cancel_event.is_set():
                raise IngestCancelled("ingest cancelled")
            seg_words = getattr(seg, "words", None) or []
            for w in seg_words:
                if w.start is None or w.end is None:
                    continue
                start = max(0.0, float(w.start))
                end = max(start, float(w.end))
                words.append(TranscriptWord(word=str(w.word), start=start, end=end))

        detected_lang = getattr(info, "language", None) if info is not None else None
        return Transcript(words=words, language=detected_lang)


def map_text_to_window(transcript: Transcript, start_s: float, end_s: float) -> str:
    """Return the joined transcript text for words overlapping [start_s, end_s).

    A word "overlaps" the window if its [w.start, w.end) range intersects
    [start_s, end_s). Zero-duration words are assigned to the single window
    satisfying `start_s <= w.start < end_s`. Whitespace is normalized; empty
    results return ''.
    """
    parts: list[str] = []
    for w in transcript.words:
        if w.end <= w.start:
            overlaps = start_s <= w.start < end_s
        else:
            overlaps = w.start < end_s and w.end > start_s
        if overlaps:
            stripped = w.word.strip()
            if stripped:
                parts.append(stripped)
    return " ".join(parts)


_cache_lock = threading.Lock()
_cache: dict[tuple[str, str, str], WhisperTranscriber] = {}


def get_transcriber(
    model_name: str = "small.en",
    device: str = "auto",
    compute_type: str = "default",
) -> WhisperTranscriber:
    """Return a process-cached transcriber for the given configuration.

    Calls with the same (model_name, device, compute_type) tuple return the
    same instance; the underlying model is loaded exactly once.
    """
    if device not in VALID_DEVICES:
        raise ValueError(f"unknown device {device!r}; expected one of {sorted(VALID_DEVICES)}")
    # faster-whisper / CTranslate2 supports "cpu", "cuda", and "auto" — not
    # Apple's "mps". Fall back to "cpu" so callers passing a resolved torch
    # device (e.g. `ui_app.build_context` on Apple Silicon) don't crash.
    resolved_device = "cpu" if device == "mps" else device
    key = (model_name, resolved_device, compute_type)
    with _cache_lock:
        existing = _cache.get(key)
        if existing is not None:
            return existing
        model = _load_model(model_name, resolved_device, compute_type)
        transcriber = WhisperTranscriber(model_name, resolved_device, compute_type, model)
        _cache[key] = transcriber
        return transcriber


def _reset_cache_for_tests() -> None:
    with _cache_lock:
        _cache.clear()
