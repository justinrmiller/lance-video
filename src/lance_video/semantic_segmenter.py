"""Cut a video where its meaning changes, as judged by a local language model.

The video is first broken into numbered "moments": sentences and, where nobody
speaks, shots. The model reads them in order and names the ones where a new part
begins. It only ever picks from those numbers, so every cut falls between
sentences or on a picture change and no timestamp can be made up. Length plays no
role: a part lasts as long as its subject does.
"""

from __future__ import annotations

import itertools
import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from pydantic import BaseModel, Field, create_model

from lance_video.models import TranscriptWord
from lance_video.shots import ShotChange
from lance_video.vlm import LocalVLM

logger = logging.getLogger(__name__)

# A pause this long separates moments even without punctuation, which some
# transcripts lack.
_PAUSE_SECONDS = 1.0
# A pause this long is a wordless moment of its own.
_SILENCE_SECONDS = 4.0
# Cuts next to speech leave this much room around the words.
_ROOM_SECONDS = 0.25

# Transcript sent per request, about 15,000 tokens. Longer videos take several.
_BATCH_CHARS = 60_000
_PART_TOKENS = 8192

_PICTURES_PER_REQUEST = 6
# Shots often open mid-transition, so look a little later.
_PICTURE_DELAY_SECONDS = 1.0

_PROMPT = """\
Below is a video in order, one numbered moment per line: a sentence someone says, or a shot \
where nobody speaks. Notes in parentheses say when the picture changes and what it shows.

Divide the video into parts by meaning. A part is one scene, idea, question, example or event. \
Start a new part where the subject or purpose changes: a new topic, a new problem, a new question \
from the audience, or in a story a new place, time or situation. Ignore length completely: a part \
may be two moments or two hundred. A changed picture is only a hint; do not start a part there if \
the same idea or scene continues. A sentence that introduces what comes next, such as "now let's \
look at...", belongs to the part it introduces.

List the parts in order. For each, give a short specific title, one sentence summarizing it, and \
the number of its first moment. The first part starts at {first}.

{moments}"""

_PICTURE_PROMPT = """\
These are {n} pictures from one video, in order. Describe each in one short sentence: the place \
and what is happening, or for a slide or screen its title and subject. Give exactly {n} \
descriptions."""


@dataclass(frozen=True)
class Moment:
    """The smallest stretch a part can begin with. It lasts until the next one."""

    start_s: float
    text: str = ""
    picture_changes: bool = False
    picture: str = ""


@dataclass(frozen=True)
class Part:
    """A stretch of video about one thing."""

    start_s: float
    end_s: float
    title: str = ""
    summary: str = ""


def picture_times(duration_s: float, shots: Sequence[ShotChange]) -> list[float]:
    """One moment to look at for the opening picture and after each shot change."""
    starts = [0.0, *(s.t_s for s in shots)]
    return [
        start + min(_PICTURE_DELAY_SECONDS, (end - start) / 2)
        for start, end in itertools.pairwise([*starts, duration_s])
    ]


def describe_pictures(
    vlm: LocalVLM,
    jpegs: Sequence[bytes],
    *,
    check_cancelled: Callable[[], None] = lambda: None,
) -> list[str]:
    """Return a one-sentence description of each picture."""
    out: list[str] = []
    for batch in itertools.batched(jpegs, _PICTURES_PER_REQUEST, strict=False):
        check_cancelled()
        n = len(batch)
        schema = create_model(
            "Pictures", descriptions=(list[str], Field(min_length=n, max_length=n))
        )
        reply = vlm.ask(
            _PICTURE_PROMPT.format(n=n), schema, images=batch, max_tokens=400 * n
        ).model_dump()
        out += reply["descriptions"]
    return out


def find_moments(
    duration_s: float,
    words: Sequence[TranscriptWord],
    shots: Sequence[ShotChange],
    pictures: Sequence[str] = (),
) -> list[Moment]:
    """Break the video into moments covering it from 0.

    `pictures` describes the opening picture and then the one after each shot change.
    """
    if not math.isfinite(duration_s) or duration_s <= 0:
        return []
    sentences: list[list[TranscriptWord]] = []
    for word in words:
        last = sentences[-1][-1] if sentences else None
        if last is None or last.is_sentence_end or word.start - last.end >= _PAUSE_SECONDS:
            sentences.append([])
        sentences[-1].append(word)

    # Each start time with what is said from then on.
    starts: dict[float, str] = {0.0: ""}
    quiet_from = 0.0
    for sentence in [*sentences, []]:
        quiet_to = sentence[0].start if sentence else duration_s
        changes = [s for s in shots if quiet_from <= s.t_s <= quiet_to]
        if quiet_to - quiet_from >= _SILENCE_SECONDS:
            if quiet_from > 0.0:
                starts.setdefault(quiet_from + _ROOM_SECONDS, "")
            for change in changes:
                starts.setdefault(change.t_s, "")
            speech_from = quiet_to - _ROOM_SECONDS
            if changes and changes[-1].t_s > speech_from:
                speech_from = changes[-1].t_s  # the words belong to the new picture
        elif changes:
            speech_from = max(changes, key=lambda s: s.score).t_s
        else:
            speech_from = max(quiet_to - _ROOM_SECONDS, (quiet_from + quiet_to) / 2)
        if sentence:
            text = " ".join(w.word.strip() for w in sentence)
            if speech_from < _SILENCE_SECONDS and len(starts) == 1 and not starts[0.0]:
                speech_from = 0.0  # don't split off the instant before the first words
            starts[speech_from] = f"{starts.get(speech_from, '')} {text}".strip()
            quiet_from = max(quiet_from, sentence[-1].end)

    times = sorted(t for t in starts if t < duration_s)
    descriptions = list(pictures) or [""] * (len(shots) + 1)
    seen = list(zip([0.0, *(s.t_s for s in shots)], descriptions, strict=True))
    moments = []
    for start, end in itertools.pairwise([*times, duration_s]):
        new = [description for t, description in seen if start <= t < end]
        moments.append(Moment(start, starts[start], bool(new), "; then ".join(filter(None, new))))
    return moments


def semantic_parts(
    vlm: LocalVLM,
    duration_s: float,
    moments: Sequence[Moment],
    *,
    check_cancelled: Callable[[], None] = lambda: None,
) -> list[Part]:
    """Return contiguous parts covering [0, duration_s], one per change of meaning."""
    if not moments:
        return []
    if len(moments) == 1:
        return [Part(0.0, duration_s)]
    lines = [_line(i, m) for i, m in enumerate(moments)]
    found: dict[int, tuple[str, str]] = {}
    first = 0
    while first < len(lines):
        check_cancelled()
        end = _batch_end(lines, first)
        batch = _ask_for_parts(vlm, lines, first, end)
        found |= batch
        last = max(batch)
        # The last part may go on past this batch, so the next one starts over from
        # there. A part filling the whole batch has to be cut at its end.
        first = last if end < len(lines) and last > first else end
    cuts = sorted(found)
    ends = [*(moments[i].start_s for i in cuts[1:]), duration_s]
    return [Part(moments[i].start_s, end_s, *found[i]) for i, end_s in zip(cuts, ends, strict=True)]


def _line(number: int, moment: Moment) -> str:
    note = ""
    if moment.picture_changes:
        note = f" (picture changes: {moment.picture})" if moment.picture else " (picture changes)"
    return f"[{number}]{note} {moment.text or '(no speech)'}"


def _batch_end(lines: Sequence[str], first: int) -> int:
    size = 0
    for i in range(first, len(lines)):
        size += len(lines[i])
        if size > _BATCH_CHARS and i > first:
            return i
    return len(lines)


def _ask_for_parts(
    vlm: LocalVLM, lines: Sequence[str], first: int, end: int
) -> dict[int, tuple[str, str]]:
    """Map the first moment of each part in `lines[first:end]` to its title and summary."""

    # The limits are part of the schema the server enforces, so the model can't
    # answer with a moment that doesn't exist.
    class Found(BaseModel):
        title: str
        summary: str
        first_moment: int = Field(ge=first, lt=end)

    class Parts(BaseModel):
        parts: list[Found] = Field(min_length=1)

    prompt = _PROMPT.format(first=first, moments="\n".join(lines[first:end]))
    parts = vlm.ask(prompt, Parts, max_tokens=_PART_TOKENS).parts
    parts.sort(key=lambda p: p.first_moment)
    parts[0].first_moment = first
    out: dict[int, tuple[str, str]] = {}
    for p in parts:
        out.setdefault(p.first_moment, (p.title.strip(), p.summary.strip()))
    return out
