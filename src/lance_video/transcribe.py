from __future__ import annotations

import logging
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from lance_video.device import VALID_DEVICES
from lance_video.models import IngestCancelled, Transcript, TranscriptWord

logger = logging.getLogger(__name__)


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


def _audio_channel_count(path: Path) -> int:
    """Channels in the first audio track, or 0 when there is no audio track."""
    cmd = [
        _ffprobe_path(),
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=channels",
        "-of",
        "csv=p=0",
        str(path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise TranscribeError(f"ffprobe failed for {path}: {result.stderr.strip()}")
    # MPEG-TS can list a stream once per program, so read only the first line.
    lines = result.stdout.split()
    return max(1, int(lines[0])) if lines else 0


# A mono mix this far below its louder channel means the channels cancelled out.
# Ordinary stereo never gets close: unrelated channels lose 3 dB, and sound in
# only one channel loses 6 dB.
_CANCELLATION_POWER_RATIO = 0.1  # -10 dB


def _downmix_stereo(stereo: np.ndarray, *, block: int) -> np.ndarray:
    """Average `(n, 2)` samples to mono without losing opposite-phase audio.

    Some recordings carry one channel inverted, so L + R is near silence and
    Whisper hallucinates filler such as "Thank you." Any `block`-sample stretch
    where that happens uses its louder channel instead of the average.
    """
    mono = stereo.mean(axis=1, dtype=np.float32)
    for start in range(0, len(mono), block):
        window = stereo[start : start + block]
        channel_power = np.mean(window**2, axis=0)
        mix_power = np.mean(mono[start : start + block] ** 2)
        if mix_power < _CANCELLATION_POWER_RATIO * channel_power.max():
            mono[start : start + block] = window[:, channel_power.argmax()]
    return mono


def _decode_audio_ffmpeg(path: Path, *, sample_rate: int = 16_000) -> np.ndarray | None:
    """Decode the first audio track to 16 kHz mono float32 aligned to video t=0.

    Using ffmpeg directly avoids `faster-whisper` 1.2.1 calling `av.open(...,
    metadata_errors="ignore")`, which raises `TypeError` on PyAV 19.x.
    `aresample=async=1:first_pts=0` preserves leading silence on delayed audio
    tracks without injecting artificial silence into shared-offset streams
    like MPEG-TS. ffmpeg goes no lower than stereo; `_downmix_stereo` does the mono
    step because `-ac 1` silences recordings with one channel inverted.
    """
    source_channels = _audio_channel_count(path)
    if source_channels == 0:
        return None
    # Leave mono alone: ffmpeg attenuates it by 3 dB when expanding to stereo.
    channels = min(source_channels, 2)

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
        str(channels),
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
    samples = np.frombuffer(result.stdout, dtype=np.float32)
    if channels == 1:
        return samples.copy()
    return _downmix_stereo(samples.reshape(-1, 2), block=sample_rate)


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


def _resolve_backend(device: str, compute_type: str) -> tuple[str, str]:
    """Pick the CTranslate2 `(device, compute_type)` to load Whisper with.

    `auto` prefers CUDA, then Apple's MPS, then CPU, based on what this
    CTranslate2 build supports (which can differ from torch). Its own `auto` never
    picks MPS, although that gives the same transcripts at over twice the CPU
    speed. `default` becomes float16 where the device supports it, else float32.
    """
    import ctranslate2

    # `get_mps_device_count` is missing from CTranslate2 builds without MPS support.
    has_mps = getattr(ctranslate2, "get_mps_device_count", lambda: 0)() > 0
    if device == "auto":
        has_cuda = ctranslate2.get_cuda_device_count() > 0
        device = "cuda" if has_cuda else "mps" if has_mps else "cpu"
    elif device == "mps" and not has_mps:
        device = "cpu"
    if compute_type == "default":
        supported = ctranslate2.get_supported_compute_types(device)
        compute_type = "float16" if "float16" in supported else "float32"
    return device, compute_type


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
    resolved_device, resolved_type = _resolve_backend(device, compute_type)
    key = (model_name, resolved_device, resolved_type)
    with _cache_lock:
        existing = _cache.get(key)
        if existing is not None:
            return existing
        try:
            model = _load_model(model_name, resolved_device, resolved_type)
        except (RuntimeError, ValueError) as exc:
            if resolved_device != "mps":
                raise
            # CTranslate2 still calls its MPS backend experimental.
            logger.warning("could not load Whisper on MPS, using CPU instead: %s", exc)
            resolved_device, resolved_type = _resolve_backend("cpu", compute_type)
            model = _load_model(model_name, resolved_device, resolved_type)
        transcriber = WhisperTranscriber(model_name, resolved_device, resolved_type, model)
        _cache[key] = transcriber
        return transcriber


def _reset_cache_for_tests() -> None:
    with _cache_lock:
        _cache.clear()
