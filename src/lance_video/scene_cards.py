"""Scene cards: what each segment shows, described by a local vision-language model.

A card is made from a few frames and the words spoken during the segment. The
segment's title and summary are deliberately not shown to the model: they are
themselves guesses, and it repeats their mistakes. They are only added to the text
that is searched.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, get_args

from pydantic import BaseModel, Field

from lance_video import search, store
from lance_video.config import FrameSamplingConfig
from lance_video.embed_text import E5Embedder
from lance_video.frames import FrameExtractError, extract_keyframe
from lance_video.store import SceneCard, Topic
from lance_video.vlm import LocalVLM, VLMError

logger = logging.getLogger(__name__)

# Raise this when the instructions or fields change; older cards are then redone.
PROMPT_VERSION = 1

_MAX_PICTURES = 6
_SECONDS_PER_PICTURE = 4.0
# Larger than the stored frames, so small text can be read.
_PICTURE_EDGE = 1024
# About 10,000 tokens, which leaves room for the pictures.
_MAX_SPEECH_CHARS = 40_000

_FILLERS = frozenset({"", "none", "unclear", "unknown", "n/a"})
# What the model answers for a slide's place, however it is told to say "unclear".
_NOT_PLACES = _FILLERS | {"slide", "screen", "computer screen", "chart"}

Kind = Literal[
    "dialogue",
    "action",
    "talk",
    "slide or screen",
    "demo",
    "question and answer",
    "montage",
    "credits",
    "other",
]
Setting = Literal["indoors", "outdoors", "both", "unclear"]
TimeOfDay = Literal["day", "night", "dawn or dusk", "unclear"]
Mood = Literal[
    "neutral",
    "tense",
    "frightening",
    "sad",
    "joyful",
    "funny",
    "romantic",
    "mysterious",
    "angry",
    "calm",
    "triumphant",
]
_Phrases = Annotated[list[Annotated[str, Field(max_length=160)]], Field(max_length=6)]
_Lines = Annotated[list[Annotated[str, Field(max_length=120)]], Field(max_length=16)]


class CardAnswer(BaseModel):
    """What the model fills in."""

    description: str = Field(max_length=800)
    kind: Kind
    place: str = Field(max_length=80)
    setting: Setting
    time_of_day: TimeOfDay
    mood: Mood
    people: _Phrases
    actions: _Phrases
    objects: _Phrases
    topics: _Phrases
    screen_text: _Lines


def _options(choices: Any) -> str:
    return ", ".join(get_args(choices))


# The schema already limits these answers, but the model has to be told the options
# too: otherwise it starts writing "suspenseful" and is forced into "sad".
_PROMPT = f"""\
These {{n}} pictures are from one segment of a video, in order. This is what is said during it:

{{speech}}

Describe only this segment, using only what these pictures show and these words say. If you \
recognize the video, add nothing you know about it from elsewhere.

- description: two sentences on what is seen and what happens.
- kind: exactly one of: {_options(Kind)}. Dialogue is people talking to each other. Talk is one \
person addressing an audience or the camera, or a narrator. Action is things happening with \
little talk. Question and answer is an audience asking questions, even while a slide is shown. \
Slide or screen is mainly slides, charts or software. Montage is many short unrelated shots.
- place: the kind of place in a few words, such as "cellar" or "city street"; "unclear" only if \
nothing shows it, or a slide, chart or screen fills the picture.
- setting: exactly one of: {_options(Setting)}. Judge it from walls, furniture, sky or streets, \
never from a slide, chart or screen.
- time_of_day: exactly one of: {_options(TimeOfDay)}.
- mood: exactly one of: {_options(Mood)}. Use neutral for slides, charts and software.
- people: one short description of each different person seen, by looks and not by name. The same \
person in several pictures counts once. Leave out anyone who is only heard: a slide, chart or \
screen with a voice over it has no people.
- actions, objects: a few words each, most important first.
- topics: what the segment is about, from both the words and the pictures. Give at least one \
unless there is nothing to see or hear.
- screen_text: words readable in the pictures, copied exactly with their capitals, one line per \
item. Never put spoken words here.

Use an empty list or "unclear" when there is nothing to report. Do not guess."""


@dataclass(frozen=True)
class CardResult:
    """How one segment went. `card` is None if it failed, and `error` says why."""

    start_s: float
    end_s: float
    card: SceneCard | None = None
    error: str = ""

    def __str__(self) -> str:
        note = self.card.description if self.card else f"FAILED: {self.error}"
        return f"{search.format_time_range(self.start_s, self.end_s)}  {note}"


def describe_segment(vlm: LocalVLM, speech: str, pictures: Sequence[bytes]) -> CardAnswer:
    """Ask the model for one segment's card. `pictures` are JPEGs in time order."""
    speech = speech.strip()
    if len(speech) > _MAX_SPEECH_CHARS:
        speech = speech[:_MAX_SPEECH_CHARS] + " ..."
    prompt = _PROMPT.format(n=len(pictures), speech=speech or "(no speech)")
    answer = vlm.ask(prompt, CardAnswer, images=pictures, max_tokens=2048)
    place = answer.place.strip()
    lists = ("people", "actions", "objects", "topics", "screen_text")
    tidied: dict[str, Any] = {name: _tidy(getattr(answer, name)) for name in lists}
    tidied["place"] = "unclear" if place.lower() in _NOT_PLACES else place
    return answer.model_copy(update=tidied)


def _tidy(items: Sequence[str]) -> list[str]:
    """Drop repeats, and the fillers the model writes in place of an empty list."""
    kept = dict.fromkeys(item.strip() for item in items)
    return [item for item in kept if item.lower() not in _FILLERS]


def searchable_text(answer: CardAnswer, topic: Topic | None) -> str:
    """Everything worth finding a segment by, without the "unclear" answers."""
    parts = [topic.title, topic.summary] if topic else []
    labels = [answer.kind, answer.place, answer.setting, answer.time_of_day, answer.mood]
    parts += [answer.description, ", ".join(x for x in labels if x.lower() != "unclear")]
    for items in (answer.people, answer.actions, answer.objects, answer.topics):
        parts.append(", ".join(items))
    parts.append(" ".join(answer.screen_text))
    return ". ".join(p.strip().rstrip(".") for p in parts if p.strip())


@dataclass(frozen=True)
class Work:
    """The segments of one video to make cards for, as the store had them."""

    video: dict[str, Any]
    segments: list[dict[str, Any]]


def find_work(tables: store.StoreTables, video_id: str, *, rebuild: bool = False) -> Work:
    """The segments of a video without an up-to-date card, or all with `rebuild`."""
    # The video is read first: if it is ingested again after this, `make_cards` sees
    # that its row changed and never puts a card on a segment it wasn't made from.
    video = store.get_video(tables, video_id)
    if video is None:
        raise ValueError(f"video {video_id!r} is not in the store")
    segments = sorted(store.get_segments_for_video(tables, video_id), key=lambda s: s["idx"])
    if rebuild:
        return Work(video, segments)
    done = {
        c.segment_id
        for c in store.get_scene_cards(tables, video_id)
        if c.prompt_version == PROMPT_VERSION
    }
    return Work(video, [s for s in segments if s["segment_id"] not in done])


def make_cards(
    tables: store.StoreTables,
    vlm: LocalVLM,
    text_embedder: E5Embedder,
    work: Work,
    *,
    check_cancelled: Callable[[], None] = lambda: None,
) -> Iterator[CardResult]:
    """Make and store a card for each segment of `work`, yielding after each one.

    Every card is stored as soon as it is made, so stopping loses only the one in
    progress. A segment the model can't describe is reported and skipped; a server
    that is gone raises `VLMError`.
    """
    video = work.video
    video_id = str(video["video_id"])
    pictures = _PictureSource(tables, video)
    topics = store.get_topics(tables, [video_id]).get(video_id, [])
    model = vlm.served_model()
    for segment in work.segments:
        check_cancelled()
        idx, start_s, end_s = int(segment["idx"]), segment["start_s"], segment["end_s"]
        shown = pictures.between(idx, start_s, end_s)
        if not shown:
            yield CardResult(start_s, end_s, error="there are no pictures of this segment")
            continue
        try:
            answer = describe_segment(vlm, segment["text"], shown)
        except VLMError as exc:
            vlm.check(check_cancelled)
            logger.warning("no card for segment %d of %s: %s", idx, video["relative_path"], exc)
            yield CardResult(start_s, end_s, error=str(exc))
            continue
        text = searchable_text(answer, topics[idx] if idx < len(topics) else None)
        card = SceneCard(
            segment_id=segment["segment_id"],
            video_id=video_id,
            idx=idx,
            **answer.model_dump(),
            text=text,
            text_embedding=text_embedder.encode_documents([text])[0].tolist(),
            model=model,
            prompt_version=PROMPT_VERSION,
        )
        # Re-ingesting meanwhile can give this segment ID to a different stretch.
        now = store.get_video(tables, video_id)
        if now is None or now["ingested_at"] != video["ingested_at"]:
            raise ValueError("the video was removed or ingested again; run analyze once more")
        store.upsert_scene_card(tables, card)
        yield CardResult(start_s, end_s, card=card)


def index_cards(tables: store.StoreTables) -> None:
    """Tidy up after `make_cards`, whose every card is a write of its own, for fast search."""
    tables.scene_cards.optimize()
    search.ensure_indexes(tables)


class _PictureSource:
    """Frames of a video: from its file, or the smaller stored ones if it's gone."""

    def __init__(self, tables: store.StoreTables, video: dict[str, Any]) -> None:
        self._tables = tables
        self._video_id = str(video["video_id"])
        self._path = Path(video["source_path"])
        self._stored: dict[int, list[bytes]] | None = None
        try:
            self._use_file = self._path.stat().st_size == video["size_bytes"]
        except OSError:
            self._use_file = False
        if not self._use_file:
            logger.warning(
                "%s is gone or has changed; using the smaller frames in the store", self._path
            )

    def between(self, idx: int, start_s: float, end_s: float) -> list[bytes]:
        if self._use_file:
            length = end_s - start_s
            n = max(1, min(_MAX_PICTURES, int(length / _SECONDS_PER_PICTURE) + 1))
            cfg = FrameSamplingConfig(max_long_edge=_PICTURE_EDGE)
            times = [start_s + length * (k + 0.5) / n for k in range(n)]
            try:
                return [extract_keyframe(self._path, t, cfg)[0] for t in times]
            except (FrameExtractError, OSError) as exc:
                logger.warning("using stored frames for segment %d: %s", idx, exc)
        if self._stored is None:
            self._stored = {}
            for frame in store.read_video_keyframes(self._tables, self._video_id):
                self._stored.setdefault(frame.idx, []).append(frame.jpeg)
        found = self._stored.get(idx, [])
        n = min(_MAX_PICTURES, len(found))
        return [found[int((k + 0.5) * len(found) / n)] for k in range(n)]
