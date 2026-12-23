"""A mind map of a video: what it is about, its main themes, and the parts in each.

The model groups parts it already titled (see `semantic_segmenter`), referring to
them by number, so every branch leads to a real stretch of the video.
"""

from __future__ import annotations

import re
import textwrap
from collections.abc import Sequence
from dataclasses import dataclass
from html import escape
from pathlib import PurePath

from pydantic import BaseModel, Field

from lance_video import store
from lance_video.search import format_time_range
from lance_video.store import MindMap, Theme, Topic
from lance_video.vlm import LocalVLM

_PROMPT = """\
These are the parts of one video, in order, each with a number, a title and a summary.

Make a mind map of it for someone who wants to understand the video without watching it. First \
write a summary of the whole video in two or three sentences: what it is, its main point, and how \
it ends. Then group the parts into its main themes, usually three to seven: subjects of a talk, or \
storylines or acts of a film. For each theme give a title of at most five words, one sentence on \
what the video says about it, and the numbers of its parts. Group by meaning, not position: parts \
far apart can share a theme, so put a question from the audience with the subject it asks about. \
Use every part exactly once.

{parts}"""


def build_mind_map(vlm: LocalVLM, video_id: str, topics: Sequence[Topic]) -> MindMap:
    """Ask the model to group a video's parts into themes. `topics` must not be empty."""

    class FoundTheme(BaseModel):
        title: str
        summary: str
        parts: list[int] = Field(min_length=1)

    class Found(BaseModel):
        summary: str
        themes: list[FoundTheme] = Field(min_length=1)

    lines = "\n".join(f"[{i}] {t.title}: {t.summary}" for i, t in enumerate(topics))
    found = vlm.ask(_PROMPT.format(parts=lines), Found, max_tokens=4096)

    # The model can repeat, skip or misnumber parts; the map must hold each once.
    owner: dict[int, int] = {}
    for n, theme in enumerate(found.themes):
        for part in theme.parts:
            if 0 <= part < len(topics):
                owner.setdefault(part, n)
    if not owner:
        owner[0] = 0
    for part in range(len(topics)):
        if part not in owner:
            owner[part] = owner[min(owner, key=lambda other: abs(other - part))]
    themes = [
        Theme(t.title.strip(), t.summary.strip(), sorted(p for p, o in owner.items() if o == n))
        for n, t in enumerate(found.themes)
    ]
    return MindMap(video_id, found.summary.strip(), [t for t in themes if t.segments])


@dataclass(frozen=True)
class Branch:
    """One part of a video as shown on its map."""

    title: str
    time: str


def display_name(path: str) -> str:
    """A video's file name without its extension or the ID that yt-dlp adds."""
    return re.sub(r"\s*\[[\w-]{11}\]$", "", PurePath(path).stem)


def video_branches(tables: store.StoreTables, video_id: str) -> list[Branch]:
    """Every part of a video in `idx` order."""
    rows = store.get_segments_for_video(tables, video_id)
    topics = store.get_topics(tables, [video_id]).get(video_id, [])
    rows.sort(key=lambda r: int(r["idx"]))
    return [
        Branch(topic.title, format_time_range(float(r["start_s"]), float(r["end_s"])))
        for r, topic in zip(rows, topics, strict=False)
    ]


def ensure_mind_map(
    tables: store.StoreTables, vlm: LocalVLM, video_id: str, *, rebuild: bool = False
) -> MindMap:
    """Return the stored map, building and storing it first if there is none."""
    stored = None if rebuild else store.get_mind_map(tables, video_id)
    if stored is not None:
        return stored
    topics = store.get_topics(tables, [video_id]).get(video_id)
    if not topics:
        raise ValueError(
            "a mind map needs titled segments; ingest this video with semantic segmentation"
        )
    vlm.check()
    mind_map = build_mind_map(vlm, video_id, topics)
    store.upsert_mind_map(tables, mind_map)
    return mind_map


# -- drawing ------------------------------------------------------------------

_WIDTH = 1500
_CENTER_W, _THEME_W, _PART_W = 220, 200, 360
_THEME_X = 200  # from the middle of the map to the near edge of a theme
_PART_X = 390  # and of a part
_PART_H, _PART_GAP, _THEME_GAP = 48, 8, 26
_LINE_H = 17
_COLORS = ("#2a78d6", "#1baf7a", "#d98a00", "#8a5cd6", "#d64545", "#0f9bb0", "#c2559d", "#6b8e23")

MIND_MAP_CSS = """
svg { width: 100%; min-width: 1000px; height: auto; display: block; }
text { fill: var(--body-text-color); font-family: var(--font); }
.box { fill: var(--background-fill-primary); stroke-width: 1.5; }
.time { fill: var(--body-text-color-subdued); }
[role=button] { cursor: pointer; outline: none; }
[role=button]:hover .box, [role=button]:focus-visible .box { stroke-width: 3; }
[role=button].picked .box { stroke-width: 3; fill: var(--background-fill-secondary); }
"""

# Reports which branch was picked, by mouse or keyboard.
MIND_MAP_JS = """
const pick = (event) => {
  const node = event.target.closest('[data-kind]');
  if (!node) return;
  event.preventDefault();
  element.querySelectorAll('.picked').forEach((n) => n.classList.remove('picked'));
  node.classList.add('picked');
  trigger('click', { kind: node.dataset.kind, number: Number(node.dataset.number) });
};
element.addEventListener('click', pick);
element.addEventListener('keydown', (event) => {
  if (event.key === 'Enter' || event.key === ' ') pick(event);
});
"""


def render_mind_map(name: str, mind_map: MindMap, branches: Sequence[Branch]) -> str:
    """Draw the map as SVG: the video in the middle, themes around it, parts outside.

    `branches` holds every segment in `idx` order. Nodes carry `data-kind` ("theme" or
    "part") and `data-number` for `MIND_MAP_JS`.
    """
    sides = _split_sides([len(t.segments) for t in mind_map.themes])
    height = max(sum(_theme_height(len(mind_map.themes[n].segments)) for n in s) for s in sides)
    height = max(height, 160) + _THEME_GAP
    middle = height / 2
    lines: list[str] = []
    nodes: list[str] = []
    for direction, side in zip((1, -1), sides, strict=True):
        y = middle - sum(_theme_height(len(mind_map.themes[n].segments)) for n in side) / 2
        for n in side:
            theme = mind_map.themes[n]
            color = _COLORS[n % len(_COLORS)]
            theme_y = y + _theme_height(len(theme.segments)) / 2
            y += _THEME_GAP / 2
            lines.append(_curve(direction, _CENTER_W / 2, middle, _THEME_X, theme_y, color, 3))
            nodes.append(
                _node("theme", n, direction, _THEME_X, theme_y, _THEME_W, theme.title, "", color)
            )
            for idx in theme.segments:
                part_y = y + _PART_H / 2
                branch = branches[idx]
                near = _THEME_X + _THEME_W
                lines.append(_curve(direction, near, theme_y, _PART_X + 40, part_y, color, 1.5))
                nodes.append(
                    _node(
                        "part",
                        idx,
                        direction,
                        _PART_X + 40,
                        part_y,
                        _PART_W - 45,
                        branch.title,
                        branch.time,
                        color,
                    )
                )
                y += _PART_H + _PART_GAP
            y += _THEME_GAP / 2
    center = _text(_WIDTH / 2, middle, _wrap(name, 23, 4), 15, bold=True)
    box_h = 100
    return (
        f'<svg viewBox="0 0 {_WIDTH} {height:.0f}" role="group" '
        f'aria-label="Mind map of {escape(name)}">'
        f"{''.join(lines)}{''.join(nodes)}"
        f'<rect class="box" x="{(_WIDTH - _CENTER_W) / 2}" y="{middle - box_h / 2}" '
        f'width="{_CENTER_W}" height="{box_h}" rx="18" stroke="currentColor"/>{center}</svg>'
    )


def _split_sides(sizes: Sequence[int]) -> tuple[list[int], list[int]]:
    """Put the first themes on the right and the rest on the left, evenly filled."""
    heights = [_theme_height(s) for s in sizes]
    cut = min(range(1, len(sizes) + 1), key=lambda c: abs(sum(heights[:c]) - sum(heights[c:])))
    return list(range(cut)), list(range(cut, len(sizes)))


def _theme_height(n_parts: int) -> float:
    return n_parts * (_PART_H + _PART_GAP) + _THEME_GAP


def _curve(
    direction: int, x1: float, y1: float, x2: float, y2: float, color: str, width: float
) -> str:
    a, b = _WIDTH / 2 + direction * x1, _WIDTH / 2 + direction * x2
    mid = (a + b) / 2
    return (
        f'<path d="M{a:.1f} {y1:.1f} C{mid:.1f} {y1:.1f} {mid:.1f} {y2:.1f} {b:.1f} {y2:.1f}" '
        f'fill="none" stroke="{color}" stroke-width="{width}" opacity="0.7"/>'
    )


def _node(
    kind: str,
    number: int,
    direction: int,
    near: float,
    y: float,
    width: float,
    title: str,
    time: str,
    color: str,
) -> str:
    x = _WIDTH / 2 + (near if direction > 0 else -near - width)
    if kind == "theme":
        lines = _wrap(title, 24, 3)
        body = _text(x + width / 2, y, lines, 14, bold=True)
    else:
        lines = _wrap(title, 36, 2)
        body = _text(x + 10, y, lines, 13, anchor="start")
        body += _text(x + width - 10, y, [time.partition("–")[0]], 11, anchor="end", time=True)
    height = max(_PART_H, len(lines) * _LINE_H + 16)
    label = f"{title}, {time}" if time else title
    return (
        f'<g role="button" tabindex="0" data-kind="{kind}" data-number="{number}" '
        f'aria-label="{escape(label)}"><title>{escape(label)}</title>'
        f'<rect class="box" x="{x:.1f}" y="{y - height / 2:.1f}" width="{width}" '
        f'height="{height}" rx="10" stroke="{color}"/>{body}</g>'
    )


def _text(
    x: float,
    y: float,
    lines: Sequence[str],
    size: int,
    *,
    anchor: str = "middle",
    bold: bool = False,
    time: bool = False,
) -> str:
    """Lines of text centered vertically on `y`."""
    first = y - (len(lines) - 1) * _LINE_H / 2
    spans = "".join(
        f'<tspan x="{x:.1f}" y="{first + i * _LINE_H:.1f}" dy="0.35em">{escape(line)}</tspan>'
        for i, line in enumerate(lines)
    )
    weight = ' font-weight="600"' if bold else ""
    css = ' class="time"' if time else ""
    return f'<text{css} font-size="{size}"{weight} text-anchor="{anchor}">{spans}</text>'


def _wrap(text: str, chars: int, max_lines: int) -> list[str]:
    return textwrap.wrap(text, chars, max_lines=max_lines, placeholder="…") or [""]
