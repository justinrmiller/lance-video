from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import Any

import pytest

from lance_video.mindmap import Branch, build_mind_map, display_name, render_mind_map
from lance_video.store import MindMap, Theme, Topic
from lance_video.vlm import LocalVLM


class _Replies(LocalVLM):
    themes: list[list[int]]
    prompt: str

    def __init__(self, themes: list[list[int]]) -> None:
        super().__init__()
        object.__setattr__(self, "themes", themes)

    def check(self, *_: Any) -> None:
        pass

    def ask(self, prompt: str, schema: Any, **_: Any) -> Any:
        object.__setattr__(self, "prompt", prompt)
        themes = [
            {"title": f"Theme {n}", "summary": "About it.", "parts": parts}
            for n, parts in enumerate(self.themes)
        ]
        return schema.model_validate({"summary": " Whole video. ", "themes": themes})


def _topics(n: int) -> list[Topic]:
    return [Topic(f"Part {i}", f"Summary {i}") for i in range(n)]


def test_groups_parts_that_are_far_apart() -> None:
    vlm = _Replies([[0, 3], [2, 1]])
    mind_map = build_mind_map(vlm, "v", _topics(4))
    assert mind_map.summary == "Whole video."
    assert [t.segments for t in mind_map.themes] == [[0, 3], [1, 2]]
    assert "[3] Part 3: Summary 3" in vlm.prompt


@pytest.mark.parametrize(
    ("found", "expected"),
    [
        ([[0, 1], [1, 2, 3]], [[0, 1], [2, 3]]),  # repeated part
        ([[0], [3]], [[0, 1], [2, 3]]),  # skipped parts join their nearest neighbor
        ([[0, 1, 2, 3, 99, -1]], [[0, 1, 2, 3]]),  # parts that don't exist
        ([[0, 1, 2, 3], [0]], [[0, 1, 2, 3]]),  # theme left empty
        ([[77]], [[0, 1, 2, 3]]),
    ],
)
def test_every_part_ends_up_in_one_theme(found: list[list[int]], expected: list[list[int]]) -> None:
    assert [t.segments for t in build_mind_map(_Replies(found), "v", _topics(4)).themes] == expected


@pytest.mark.parametrize("sizes", [[1], [3, 1], [1, 9, 2, 4, 1, 1, 6, 2, 2, 3]])
def test_drawing_has_a_button_per_theme_and_part_inside_the_canvas(sizes: list[int]) -> None:
    themes, first = [], 0
    for n, size in enumerate(sizes):
        themes.append(Theme(f"Theme {n}", "", list(range(first, first + size))))
        first += size
    branches = [Branch("A fairly long title for part " + "x" * 80, "00:00:01–00:00:02")] * first
    root = ET.fromstring(render_mind_map("Video", MindMap("v", "", themes), branches))
    buttons = [g for g in root.iter("g") if g.get("role") == "button"]
    assert sum(b.get("data-kind") == "theme" for b in buttons) == len(sizes)
    parts = [int(b.get("data-number", "")) for b in buttons if b.get("data-kind") == "part"]
    assert sorted(parts) == list(range(first))

    _, _, width, height = map(float, root.get("viewBox", "").split())
    boxes = [
        tuple(float(r.get(k, "")) for k in ("x", "y", "width", "height")) for r in root.iter("rect")
    ]
    assert all(x >= 0 and y >= 0 and x + w <= width and y + h <= height for x, y, w, h in boxes)
    for i, (x, y, w, h) in enumerate(boxes):
        for x2, y2, w2, h2 in boxes[i + 1 :]:
            assert x + w <= x2 or x2 + w2 <= x or y + h <= y2 or y2 + h2 <= y


def test_text_from_the_model_is_escaped() -> None:
    mind_map = MindMap("v", "", [Theme("<script>alert(1)</script>", "", [0])])
    drawing = render_mind_map('a"b<c>', mind_map, [Branch("<img onerror=x>", "0–1")])
    assert "<script" not in drawing and "<img" not in drawing
    ET.fromstring(drawing)


def test_display_name() -> None:
    assert display_name("talks/Fast Data | Summit [TwLd15HE6AM].webm") == "Fast Data | Summit"
    assert display_name("My film [restored].mkv") == "My film [restored]"
