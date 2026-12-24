from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image

from lance_video import search, store
from lance_video.config import Config, FrameSamplingConfig, SegmentationConfig
from lance_video.pipeline import process_video
from lance_video.search import (
    _rrf_fuse,
    db_info,
    ensure_indexes,
    format_timestamp,
    search_multi,
    search_text,
    search_visual,
)
from tests._fakes import fake_text_embedder, fake_transcriber, fake_vision_embedder

# -- pure helpers -------------------------------------------------------------


def test_format_timestamp_zero() -> None:
    assert format_timestamp(0.0) == "00:00:00"


def test_format_timestamp_minute_boundary() -> None:
    assert format_timestamp(60.0) == "00:01:00"
    assert format_timestamp(59.99) == "00:00:59"


def test_format_timestamp_hours() -> None:
    assert format_timestamp(754.5) == "00:12:34"
    assert format_timestamp(3601.0) == "01:00:01"


def test_format_timestamp_negative_clamped() -> None:
    assert format_timestamp(-5.0) == "00:00:00"


def test_rrf_fuse_equal_weights() -> None:
    a = [{"segment_id": "x"}, {"segment_id": "y"}]
    b = [{"segment_id": "y"}, {"segment_id": "z"}]
    fused = _rrf_fuse([a, b], k=60, limit=3, labels=("a", "b"))
    fused_dict = {sid: (score, comp) for sid, score, comp in fused}

    # x is rank 0 in list a only.
    # y is rank 1 in a and rank 0 in b — total contributions add up.
    # z is rank 1 in b only.
    expected_x = 1.0 / 61
    expected_y = 1.0 / 62 + 1.0 / 61
    expected_z = 1.0 / 62
    assert fused_dict["x"][0] == pytest.approx(expected_x)
    assert fused_dict["y"][0] == pytest.approx(expected_y)
    assert fused_dict["z"][0] == pytest.approx(expected_z)
    # y has contributions from both labels.
    assert "a" in fused_dict["y"][1]
    assert "b" in fused_dict["y"][1]


def test_rrf_fuse_weighted() -> None:
    a = [{"segment_id": "x"}]
    b = [{"segment_id": "x"}]
    # Both lists rank x at position 0; equal weight should give total 2/(60+1).
    [(sid, score, comp)] = _rrf_fuse([a, b], weights=[0.5, 0.5], k=60, limit=1)
    assert sid == "x"
    assert score == pytest.approx((0.5 + 0.5) / 61)


def test_rrf_fuse_weight_length_mismatch_rejected() -> None:
    with pytest.raises(ValueError):
        _rrf_fuse([[{"segment_id": "x"}]], weights=[0.5, 0.5], limit=1)


def test_rrf_fuse_labels_length_mismatch_rejected() -> None:
    with pytest.raises(ValueError):
        _rrf_fuse(
            [[{"segment_id": "x"}], [{"segment_id": "y"}]],
            labels=("only_one",),
            limit=1,
        )


# -- integration fixture: a small ingested DB --------------------------------


@pytest.fixture
def ingested_db(tmp_path: Path, fixture_video: Path) -> store.StoreTables:
    """Ingest the 10s fixture into a fresh DB with five 2-second segments.

    Each segment's text is one of: 'red.', 'green.', 'blue.', 'yellow.',
    'magenta.' (set by `_FakeWhisperModel`). Embeddings are deterministic
    hashes of the input strings via the shared fakes.
    """
    cfg = Config(
        segmentation=SegmentationConfig(
            strategy="fixed", segment_seconds=2.0, merge_short_tail=False
        ),
        frames=FrameSamplingConfig(max_long_edge=128, jpeg_quality=60),
        db_path=tmp_path / "db",
    )
    db = store.connect(cfg.db_path)
    tables = store.ensure_tables(db)
    store.set_embedding_models(
        tables,
        text_embed_model="fake-e5",
        vision_embed_model="fake-siglip",
    )
    process_video(
        fixture_video,
        fixture_video.parent,
        cfg,
        tables,
        transcriber=fake_transcriber(),
        text_embedder=fake_text_embedder(),
        vision_embedder=fake_vision_embedder(),
    )
    return tables


# -- search modes -------------------------------------------------------------


def test_search_text_returns_hits_with_filled_fields(ingested_db: store.StoreTables) -> None:
    # FTS needs the inverted index; build it.
    ensure_indexes(ingested_db)
    hits = search_text(ingested_db, fake_text_embedder(), "red.", limit=5)
    assert hits
    assert all(h.segment_id for h in hits)
    assert all(h.source_path.endswith(".mp4") for h in hits)
    assert all(h.start_s < h.end_s for h in hits)
    # Hybrid path should record per-source contributions.
    assert any(h.components for h in hits)


def test_search_text_scores_normalized_like_visual(ingested_db: store.StoreTables) -> None:
    # Hybrid (RRF) scores are rescaled to (0, 1] so they're comparable in range
    # to the cosine similarities the visual path surfaces, rather than the raw
    # ~0.01 RRF values.
    ensure_indexes(ingested_db)
    text_hits = search_text(ingested_db, fake_text_embedder(), "red.", limit=5)
    assert text_hits
    assert all(0.0 < h.score <= 1.0 for h in text_hits)
    # Best hit sits at the top of the normalized range.
    assert max(h.score for h in text_hits) == pytest.approx(1.0)

    visual_hits = search_visual(ingested_db, fake_vision_embedder(), query="red", limit=5)
    assert all(h.score <= 1.0 for h in visual_hits)


def test_search_multi_scores_normalized(ingested_db: store.StoreTables) -> None:
    hits = search_multi(
        ingested_db, fake_text_embedder(), fake_vision_embedder(), "anything", limit=5
    )
    assert hits
    assert all(0.0 < h.score <= 1.0 for h in hits)
    assert max(h.score for h in hits) == pytest.approx(1.0)


def test_search_text_fts_finds_exact_word(ingested_db: store.StoreTables) -> None:
    ensure_indexes(ingested_db)
    hits = search_text(ingested_db, fake_text_embedder(), "red", limit=5)
    # Top hit's text should contain the queried token (FTS contributes
    # alongside the deterministic-but-arbitrary vector ranking).
    top_texts = [h.text.lower() for h in hits]
    assert any("red" in t for t in top_texts)


def test_search_text_falls_back_to_vector_when_fts_missing(
    ingested_db: store.StoreTables,
) -> None:
    # Don't call ensure_indexes — FTS is unavailable. search_text must catch
    # the underlying error and return vector-only results.
    hits = search_text(ingested_db, fake_text_embedder(), "anything", limit=3)
    assert hits  # vector brute-force still works
    for h in hits:
        # Single-source fallback records the vector score under "vector".
        assert "vector" in h.components


def test_search_visual_text_query(ingested_db: store.StoreTables) -> None:
    hits = search_visual(ingested_db, fake_vision_embedder(), query="anything", limit=5)
    assert len(hits) == 5
    assert all(h.components.get("visual") is not None for h in hits)


def test_search_visual_with_image_path(ingested_db: store.StoreTables, tmp_path: Path) -> None:
    img_path = tmp_path / "query.jpg"
    Image.new("RGB", (32, 32), (255, 0, 0)).save(img_path, format="JPEG")
    hits = search_visual(ingested_db, fake_vision_embedder(), image=img_path, limit=3)
    assert len(hits) == 3


def test_search_visual_with_pil_image(ingested_db: store.StoreTables) -> None:
    img = Image.new("RGB", (32, 32), (255, 0, 0))
    hits = search_visual(ingested_db, fake_vision_embedder(), image=img, limit=2)
    assert len(hits) == 2


def test_search_visual_with_jpeg_bytes(ingested_db: store.StoreTables) -> None:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (0, 0, 255)).save(buf, format="JPEG")
    hits = search_visual(ingested_db, fake_vision_embedder(), image=buf.getvalue(), limit=2)
    assert len(hits) == 2


def test_search_visual_requires_query_or_image(ingested_db: store.StoreTables) -> None:
    with pytest.raises(ValueError):
        search_visual(ingested_db, fake_vision_embedder(), limit=5)
    with pytest.raises(ValueError):
        search_visual(
            ingested_db, fake_vision_embedder(), query="x", image=Image.new("RGB", (1, 1)), limit=5
        )


def test_search_multi_blends_text_and_visual(ingested_db: store.StoreTables) -> None:
    hits = search_multi(
        ingested_db,
        fake_text_embedder(),
        fake_vision_embedder(),
        "anything",
        limit=5,
        visual_weight=0.4,
    )
    assert len(hits) == 5
    for h in hits:
        assert "text" in h.components
        assert "visual" in h.components


def test_search_multi_visual_weight_extremes(ingested_db: store.StoreTables) -> None:
    text_only = search_multi(
        ingested_db,
        fake_text_embedder(),
        fake_vision_embedder(),
        "anything",
        limit=5,
        visual_weight=0.0,
    )
    visual_only = search_multi(
        ingested_db,
        fake_text_embedder(),
        fake_vision_embedder(),
        "anything",
        limit=5,
        visual_weight=1.0,
    )
    # When visual_weight=0, every fused score comes from the text leg.
    for h in text_only:
        assert h.components.get("visual", 0.0) == 0.0
    for h in visual_only:
        assert h.components.get("text", 0.0) == 0.0


def test_search_multi_rejects_out_of_range_weight(ingested_db: store.StoreTables) -> None:
    with pytest.raises(ValueError):
        search_multi(
            ingested_db,
            fake_text_embedder(),
            fake_vision_embedder(),
            "x",
            visual_weight=1.5,
        )


# -- SQL filter ---------------------------------------------------------------


def test_search_filter_restricts_results(ingested_db: store.StoreTables) -> None:
    hits = search_visual(
        ingested_db,
        fake_vision_embedder(),
        query="x",
        limit=10,
        sql_filter="idx >= 3",
    )
    assert hits
    assert all(h.idx >= 3 for h in hits)


# -- deep link ----------------------------------------------------------------


def test_hit_deep_link_format(ingested_db: store.StoreTables) -> None:
    hits = search_visual(ingested_db, fake_vision_embedder(), query="x", limit=1)
    link = hits[0].deep_link()
    assert link.startswith("file://")
    assert "#t=" in link
    assert hits[0].time_range().count(":") == 4  # HH:MM:SS–HH:MM:SS


def test_hit_deep_link_percent_encodes_special_chars() -> None:
    hit = search.SearchHit(
        segment_id="v:000000",
        video_id="v",
        source_path="/my videos/talk #1.mp4",
        relative_path="talk #1.mp4",
        idx=0,
        start_s=12.34,
        end_s=42.34,
        text="hi",
        score=1.0,
    )
    assert hit.deep_link() == "file:///my%20videos/talk%20%231.mp4#t=12.3,42.3"


# -- ensure_indexes & info ----------------------------------------------------


def test_ensure_indexes_on_small_table(ingested_db: store.StoreTables) -> None:
    """5 rows is far below IVF_PQ's 256-row training floor; the vector index
    build should be reported as skipped rather than crashing."""
    status = ensure_indexes(ingested_db)
    assert status.fts_text == "ok"
    assert status.vec_text.startswith(("ok", "skipped", "exists"))
    assert status.vec_visual.startswith(("ok", "skipped", "exists"))


def test_ensure_indexes_idempotent(ingested_db: store.StoreTables) -> None:
    first = ensure_indexes(ingested_db)
    second = ensure_indexes(ingested_db)
    # Second pass should not error; FTS already exists.
    assert second.fts_text in {"ok", "exists"}
    assert first.fts_text == "ok"


def test_ensure_indexes_replace_rebuilds(ingested_db: store.StoreTables) -> None:
    ensure_indexes(ingested_db)
    status = ensure_indexes(ingested_db, replace=True)
    # `replace=True` should not refuse on the second call.
    assert status.fts_text in {"ok", "exists"}


def test_db_info_reports_models_and_indexes(ingested_db: store.StoreTables) -> None:
    ensure_indexes(ingested_db)
    info = db_info(ingested_db, db_path=Path("/some/path"))
    assert info.db_path == "/some/path"
    assert info.videos == 1
    assert info.segments == 5
    assert info.text_embed_model == "fake-e5"
    assert info.vision_embed_model == "fake-siglip"
    assert any("text" in idx for idx in info.segment_indexes)


def test_db_info_empty_db(tmp_path: Path) -> None:
    db = store.connect(tmp_path / "empty.db")
    tables = store.ensure_tables(db)
    info = search.db_info(tables, db_path=tmp_path / "empty.db")
    assert info.videos == 0
    assert info.segments == 0
    assert info.text_embed_model is None
    assert info.vision_embed_model is None


def test_search_visual_uses_cosine_metric_for_similarity(tmp_path: Path) -> None:
    """Regression: LanceDB brute-force search defaults to L2 unless .metric('cosine')
    is specified, which breaks `1.0 - _distance` (orthogonal gave -1, opposite -3)."""
    import numpy as np

    from lance_video.schema import TEXT_EMBED_DIM, VISION_EMBED_DIM

    tables = store.ensure_tables(store.connect(tmp_path / "cosine.db"))
    store.upsert_video(
        tables,
        store.VideoRow(
            video_id="v0",
            source_path="/v0.mp4",
            relative_path="v0.mp4",
            duration_s=6.0,
            fps=30.0,
            width=320,
            height=240,
            codec="h264",
            size_bytes=100,
            ingested_at=__import__("datetime").datetime.now(__import__("datetime").UTC),
            segment_seconds=2.0,
            overlap_seconds=0.0,
            transcript_full="",
        ),
    )

    def _unit(idx: int, sign: float = 1.0) -> list[float]:
        v = [0.0] * VISION_EMBED_DIM
        v[idx] = sign
        return v

    rows = [
        store.SegmentRow(
            segment_id=f"v0:00000{i}",
            video_id="v0",
            idx=i,
            start_s=float(i * 2),
            end_s=float((i + 1) * 2),
            keyframe_t_s=float(i * 2 + 1),
            text=label,
            text_embedding=[0.0] * TEXT_EMBED_DIM,
            visual_embedding=vec,
            clip_bytes=b"clip",
            keyframe_jpeg=b"jpg",
        )
        for i, (label, vec) in enumerate(
            [("same", _unit(0, 1.0)), ("ortho", _unit(1, 1.0)), ("opp", _unit(0, -1.0))]
        )
    ]
    store.upsert_segments(tables, rows)

    class _UnitVision:
        def encode_text(self, _text: str) -> np.ndarray:
            q = np.zeros(VISION_EMBED_DIM, dtype=np.float32)
            q[0] = 1.0
            return q

    hits = search_visual(tables, _UnitVision(), query="q", limit=3)  # type: ignore[arg-type]
    by_text = {h.text: h.score for h in hits}
    assert by_text["same"] == pytest.approx(1.0, abs=1e-4)
    assert by_text["ortho"] == pytest.approx(0.0, abs=1e-4)
    assert by_text["opp"] == pytest.approx(-1.0, abs=1e-4)


def test_search_text_fts_respects_sql_filter(ingested_db: store.StoreTables) -> None:
    ensure_indexes(ingested_db)
    hits = search_text(ingested_db, fake_text_embedder(), "magenta", limit=5, sql_filter="idx >= 3")
    assert hits
    assert all(h.idx >= 3 for h in hits)


def test_normalize_fused_scores_edges() -> None:
    from lance_video.search import _normalize_fused_scores

    assert _normalize_fused_scores([]) == []
    zero = [("a", 0.0, {"text": 0.0})]
    assert _normalize_fused_scores(zero) == zero


def test_existing_index_names_handles_exception() -> None:
    from lance_video.search import _existing_index_names

    class _BrokenTable:
        def list_indices(self) -> list[object]:
            raise RuntimeError("boom")

    assert _existing_index_names(_BrokenTable()) == set()


def test_ensure_indexes_branches_with_fake_table() -> None:
    from types import SimpleNamespace

    from lancedb.index import IvfFlat, IvfPq

    class _FakeSegments:
        def __init__(
            self,
            n_rows: int,
            *,
            existing: list[str] | None = None,
            fail_fts: bool = False,
            fail_vec: bool = False,
        ) -> None:
            self._n = n_rows
            self._existing = [SimpleNamespace(name=name) for name in (existing or [])]
            self._fail_fts = fail_fts
            self._fail_vec = fail_vec
            self.configs: list[tuple[str, object, str | None]] = []

        def list_indices(self) -> list[object]:
            return self._existing

        def count_rows(self) -> int:
            return self._n

        def create_index(
            self,
            column: str,
            *,
            config: object,
            replace: bool = False,
            name: str | None = None,
        ) -> None:
            if column == "text" and self._fail_fts:
                raise RuntimeError("fts fail")
            if column != "text" and self._fail_vec:
                raise RuntimeError("vec fail")
            self.configs.append((column, config, name))

    # FTS fails, existing vector indexes stay untouched.
    fake_existing = _FakeSegments(
        300,
        existing=["text_embedding_idx", "visual_embedding_idx"],
        fail_fts=True,
    )
    st = ensure_indexes(
        SimpleNamespace(
            segments=fake_existing, frames=_FakeSegments(0), scene_cards=_FakeSegments(0)
        )
    )  # type: ignore[arg-type]
    assert st.fts_text.startswith("skipped: fts fail")
    assert st.vec_text == "exists"
    assert st.vec_visual == "exists"

    # 256 <= n < 100_000 builds IvfFlat.
    fake_flat = _FakeSegments(500)
    st_flat = ensure_indexes(
        SimpleNamespace(segments=fake_flat, frames=_FakeSegments(0), scene_cards=_FakeSegments(0))
    )  # type: ignore[arg-type]
    assert st_flat.fts_text == "ok"
    assert st_flat.vec_text == "ok"
    assert st_flat.vec_visual == "ok"
    vec_cfgs = [cfg for col, cfg, _ in fake_flat.configs if col != "text"]
    assert all(isinstance(c, IvfFlat) for c in vec_cfgs)

    # n >= 100_000 builds IvfPq.
    fake_pq = _FakeSegments(100_000)
    st_pq = ensure_indexes(
        SimpleNamespace(segments=fake_pq, frames=_FakeSegments(0), scene_cards=_FakeSegments(0))
    )  # type: ignore[arg-type]
    assert st_pq.vec_text == "ok"
    assert st_pq.vec_visual == "ok"
    pq_cfgs = [cfg for col, cfg, _ in fake_pq.configs if col != "text"]
    assert all(isinstance(c, IvfPq) for c in pq_cfgs)

    # Residual vector index error reports skipped.
    fake_fail = _FakeSegments(500, fail_vec=True)
    st_fail = ensure_indexes(
        SimpleNamespace(segments=fake_fail, frames=_FakeSegments(0), scene_cards=_FakeSegments(0))
    )  # type: ignore[arg-type]
    assert st_fail.vec_text.startswith("skipped: vec fail")
    assert st_fail.vec_visual.startswith("skipped: vec fail")


def test_index_label_fallbacks() -> None:
    from types import SimpleNamespace

    from lance_video.search import _index_label

    assert _index_label(SimpleNamespace(name="idx_only", columns=[])) == "idx_only"
    assert _index_label(SimpleNamespace(name="", columns=["text"])) == "text"
    assert _index_label("raw-obj") == "'raw-obj'"


def test_rrf_fuse_skips_zero_weight_and_nonpositive_limit() -> None:
    a = [{"segment_id": "x"}, {"segment_id": "y"}]
    b = [{"segment_id": "only_zero"}]
    assert _rrf_fuse([a, b], weights=[1.0, 0.0], limit=0, labels=("a", "b")) == []
    fused = _rrf_fuse([a, b], weights=[1.0, 0.0], limit=10, labels=("a", "b"))
    assert [sid for sid, _, _ in fused] == ["x", "y"]
    assert all("b" not in comp for _, _, comp in fused)


def test_search_rejects_nonpositive_limit(ingested_db: store.StoreTables) -> None:
    with pytest.raises(ValueError, match="limit must be >= 1"):
        search_text(ingested_db, fake_text_embedder(), "red", limit=0)
    with pytest.raises(ValueError, match="limit must be >= 1"):
        search_visual(ingested_db, fake_vision_embedder(), query="red", limit=0)
    with pytest.raises(ValueError, match="limit must be >= 1"):
        search_multi(ingested_db, fake_text_embedder(), fake_vision_embedder(), "red", limit=0)


def test_search_multi_skips_zero_weight_encoder(ingested_db: store.StoreTables) -> None:
    class _ExplodingEncoder:
        def encode_query(self, _q: str) -> object:
            raise AssertionError("text encoder should not be called")

        def encode_text(self, _q: str) -> object:
            raise AssertionError("vision encoder should not be called")

    text_only = search_multi(
        ingested_db,
        fake_text_embedder(),
        _ExplodingEncoder(),  # type: ignore[arg-type]
        "anything",
        limit=5,
        visual_weight=0.0,
    )
    assert text_only
    assert all("visual" not in h.components for h in text_only)

    visual_only = search_multi(
        ingested_db,
        _ExplodingEncoder(),  # type: ignore[arg-type]
        fake_vision_embedder(),
        "anything",
        limit=5,
        visual_weight=1.0,
    )
    assert visual_only
    assert all("text" not in h.components for h in visual_only)


def _add_card(tables: store.StoreTables, idx: int, text: str, **fields: str) -> str:
    """Give segment `idx` of the ingested video a scene card with this text."""
    [video] = store.list_video_names(tables)
    segment_id = store.segment_id_for(video.video_id, idx)
    labels = {"kind": "action", "place": "unclear", "setting": "indoors"}
    labels |= {"time_of_day": "day", "mood": "calm", **fields}
    [vec] = fake_text_embedder().encode_documents([text])
    card = store.SceneCard(
        segment_id=segment_id,
        video_id=video.video_id,
        idx=idx,
        description=text,
        **labels,
        people=[],
        actions=[],
        objects=[],
        topics=[],
        screen_text=[],
        text=text,
        text_embedding=vec.tolist(),
        model="fake",
        prompt_version=1,
    )
    store.upsert_scene_card(tables, card)
    return segment_id


def test_text_search_finds_words_only_on_a_card(ingested_db: store.StoreTables) -> None:
    sid = _add_card(ingested_db, 3, "a severed head hangs on the door")
    status = ensure_indexes(ingested_db)
    assert status.fts_cards == "ok" and status.vec_cards.startswith("skipped (need")
    hits = search_text(ingested_db, fake_text_embedder(), "severed head")
    [found] = [h for h in hits if "fts" in h.components]
    assert found.segment_id == sid
    # The hit is the segment itself: its times and speech, plus what the card says is seen.
    assert (found.start_s, found.text) == (6.0, "yellow.")
    assert found.description == "a severed head hangs on the door"
    assert len({h.segment_id for h in hits}) == len(hits) == 5


def test_a_card_does_not_count_twice(ingested_db: store.StoreTables) -> None:
    """A segment matching in both its speech and its card scores as if in one."""
    _add_card(ingested_db, 1, "green.")
    ensure_indexes(ingested_db)
    hits = search_text(ingested_db, fake_text_embedder(), "green")
    [green] = [h for h in hits if "fts" in h.components]
    assert green.idx == 1
    assert green.components["fts"] == pytest.approx(0.5 / 61)


def test_closer_of_speech_and_card_ranks_a_segment(ingested_db: store.StoreTables) -> None:
    embedder = fake_text_embedder()
    qvec = embedder.encode_passages(["a red car"])[0]
    sid = _add_card(ingested_db, 4, "a red car")
    rows = search._meaning_search(ingested_db, qvec, 10, search._Scope())
    assert rows[0]["segment_id"] == sid and len(rows) == 5
    assert rows[0]["_distance"] == pytest.approx(0.0, abs=1e-5)


def test_card_search_survives_a_missing_word_index(ingested_db: store.StoreTables) -> None:
    ensure_indexes(ingested_db)
    _add_card(ingested_db, 0, "a severed head")
    hits = search_text(ingested_db, fake_text_embedder(), "green")
    assert any("fts" in h.components for h in hits)


def test_card_filters_work_in_every_mode(ingested_db: store.StoreTables) -> None:
    _add_card(ingested_db, 1, "one", mood="tense", place="Wine cellar")
    _add_card(ingested_db, 2, "two", mood="tense", place="hallway")
    _add_card(ingested_db, 3, "three", mood="calm", place="the host's cellar")
    ensure_indexes(ingested_db)

    def found(sql_filter: str | None = None, **asked: str) -> list[set[int]]:
        card_filter = store.card_filter_sql(**asked)
        both = {"sql_filter": sql_filter, "card_filter": card_filter}
        text, vision = fake_text_embedder(), fake_vision_embedder()
        return [
            {h.idx for h in search_text(ingested_db, text, "green", **both)},
            {h.idx for h in search_visual(ingested_db, vision, query="green", **both)},
            {h.idx for h in search_multi(ingested_db, text, vision, "green", **both)},
        ]

    assert found(mood="tense") == [{1, 2}] * 3
    assert found(place="cellar") == [{1, 3}] * 3
    assert found(place="host's") == [{3}] * 3
    assert found(mood="tense", place="cellar") == [{1}] * 3
    assert found(mood="funny") == [set()] * 3
    # `start_s` is not a column of the cards, and OR must not escape the card filter.
    assert found("start_s >= 4 OR idx = 0", mood="tense") == [{2}] * 3
    assert found("start_s >= 4") == [{2, 3, 4}] * 3
    assert store.card_filter_sql() is None


def test_visual_search_ranks_segments_by_best_frame(tmp_path: Path) -> None:
    import numpy as np

    from lance_video.schema import TEXT_EMBED_DIM, VISION_EMBED_DIM

    def vec(cos: float) -> list[float]:
        v = [0.0] * VISION_EMBED_DIM
        v[0], v[1] = cos, (1 - cos * cos) ** 0.5
        return v

    class _Embedder:
        def encode_text(self, _text: str) -> np.ndarray:
            return np.array(vec(1.0), dtype=np.float32)

    tables = store.ensure_tables(store.connect(tmp_path / "db"))
    # Main keyframes favor segment 1, but a brief moment in segment 0 fits best.
    mains = {0: 0.1, 1: 0.6, 2: 0.5}
    extras = {0: [(1.0, 0.2), (9.0, 0.95)], 1: [(11.0, 0.55), (19.0, 0.3)]}
    store.upsert_segments(
        tables,
        [
            store.SegmentRow(
                segment_id=store.segment_id_for("v", i),
                video_id="v",
                idx=i,
                start_s=i * 10.0,
                end_s=i * 10.0 + 10,
                keyframe_t_s=i * 10.0 + 5,
                text="words",
                text_embedding=[1.0] + [0.0] * (TEXT_EMBED_DIM - 1),
                visual_embedding=vec(cos),
                clip_bytes=b"clip",
                keyframe_jpeg=b"jpeg",
            )
            for i, cos in mains.items()
        ],
    )
    store.upsert_frames(
        tables,
        [
            store.FrameRow(
                segment_id=store.segment_id_for("v", i),
                video_id="v",
                idx=i,
                start_s=i * 10.0,
                end_s=i * 10.0 + 10,
                keyframe_t_s=t,
                text="words",
                frames_per_segment=3,
                visual_embedding=vec(cos),
                keyframe_jpeg=b"jpeg",
            )
            for i, found in extras.items()
            for t, cos in found
        ],
    )

    hits = search_visual(tables, _Embedder(), query="x", limit=10)  # type: ignore[arg-type]
    assert [(h.idx, h.frame_t_s) for h in hits] == [(0, 9.0), (1, 15.0), (2, 25.0)]
    assert hits[0].score == pytest.approx(0.95, abs=1e-3)
    top = search_visual(
        tables,
        _Embedder(),  # type: ignore[arg-type]
        query="x",
        limit=1,
        sql_filter="start_s >= 10 AND text LIKE '%words%'",
    )
    assert [h.idx for h in top] == [1]
    assert db_info(tables).frames == 7
