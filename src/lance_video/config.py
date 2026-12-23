from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from lance_video.device import VALID_DEVICES
from lance_video.vlm import DEFAULT_VLM_MODEL, DEFAULT_VLM_URL, LocalVLM

# Upper bound on `FrameSamplingConfig.frames_per_segment`. Visual search relies on
# it to over-fetch enough frames to rank whole segments.
MAX_FRAMES_PER_SEGMENT = 12

DEFAULT_INCLUDE = ("*.mp4", "*.mkv", "*.mov", "*.webm")


SegmentStrategy = Literal["semantic", "fixed"]


class SegmentationConfig(BaseModel):
    # "semantic" has a local language model cut where the subject or scene changes,
    # however long that takes; "fixed" cuts every `segment_seconds`.
    strategy: SegmentStrategy = "semantic"
    # For "semantic": tell the model what each new picture shows.
    describe_pictures: bool = True
    # The rest only apply to "fixed".
    segment_seconds: float = Field(default=30.0, gt=0.0, allow_inf_nan=False)
    overlap_seconds: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    merge_short_tail: bool = True
    min_tail_seconds: float = Field(default=5.0, ge=0.0, allow_inf_nan=False)
    sentence_snap_tolerance_seconds: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _validate_step(self) -> SegmentationConfig:
        step = self.segment_seconds - self.overlap_seconds
        if self.strategy == "fixed" and step <= 0:
            raise ValueError(
                f"step must be > 0; segment_seconds ({self.segment_seconds}) - "
                f"overlap_seconds ({self.overlap_seconds}) = {step}"
            )
        return self


class FrameSamplingConfig(BaseModel):
    position: float = 0.5
    # 1 samples a single frame at `position`; more are spread evenly over the segment.
    frames_per_segment: int = Field(default=1, ge=1, le=MAX_FRAMES_PER_SEGMENT)
    jpeg_quality: int = Field(default=85, ge=1, le=100)
    max_long_edge: int = Field(default=512, gt=0)

    @field_validator("position", mode="before")
    @classmethod
    def _clamp_position(cls, value: float) -> float:
        v = float(value)
        if not math.isfinite(v):
            raise ValueError(f"position must be finite, got {value!r}")
        if v < 0.0:
            return 0.0
        if v > 1.0:
            return 1.0
        return v


class Config(BaseModel):
    """Top-level pipeline configuration.

    Bundles segmentation and frame-sampling knobs with the model identifiers,
    device, IO paths, and filter globs the CLI needs. The CLI constructs this
    directly from its flags; the field defaults below are the fallback.
    """

    segmentation: SegmentationConfig = Field(default_factory=SegmentationConfig)
    frames: FrameSamplingConfig = Field(default_factory=FrameSamplingConfig)

    whisper_model: str = "small.en"
    text_embed_model: str = "intfloat/multilingual-e5-large-instruct"
    vision_embed_model: str = "google/siglip2-so400m-patch14-384"
    # Server for the local model that semantic segmentation needs.
    vlm_url: str = DEFAULT_VLM_URL
    vlm_model: str = DEFAULT_VLM_MODEL

    device: str = "auto"
    db_path: Path | str = Path("./lance-video.db")

    include: tuple[str, ...] = DEFAULT_INCLUDE
    exclude: tuple[str, ...] = ()

    workers: int = Field(default=1, ge=1)

    @field_validator("db_path", mode="before")
    @classmethod
    def _normalize_db_path(cls, value: Path | str) -> Path | str:
        if isinstance(value, str) and "://" in value:
            return value
        return Path(value)

    @field_validator("vlm_url")
    @classmethod
    def _validate_vlm_url(cls, value: str) -> str:
        LocalVLM(value)
        return value

    @field_validator("device")
    @classmethod
    def _validate_device(cls, value: str) -> str:
        if value not in VALID_DEVICES:
            raise ValueError(f"unknown device {value!r}; expected one of {sorted(VALID_DEVICES)}")
        return value
