"""Editing Decision List: the single contract between analysis and rendering.

All times in `segments[].src_*` and `removed_silences` are SOURCE time. Everything else
(captions, camera, transitions) is OUTPUT time, derived through the segment mapping.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

EDL_VERSION = 1


class Region(BaseModel):
    """Normalised (0..1) rectangle in source frame coordinates."""
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    w: float = Field(gt=0, le=1)
    h: float = Field(gt=0, le=1)

    @model_validator(mode="after")
    def _inside(self) -> "Region":
        if self.x + self.w > 1 + 1e-6 or self.y + self.h > 1 + 1e-6:
            raise ValueError("region extends outside the frame")
        return self


class SourceInfo(BaseModel):
    duration: float = Field(gt=0)
    fps: float = Field(gt=0, default=30.0)
    width: int = Field(gt=0, default=1920)
    height: int = Field(gt=0, default=1080)


class Segment(BaseModel):
    src_in: float = Field(ge=0)
    src_out: float = Field(gt=0)
    out_in: float = Field(ge=0)
    out_out: float = Field(gt=0)


class RemovedSilence(BaseModel):
    src_start: float
    src_end: float
    kept: float = Field(ge=0, description="seconds of the original pause that were preserved around the cut")


class CaptionWord(BaseModel):
    text: str
    out_start: float = Field(ge=0)
    out_end: float = Field(gt=0)
    emphasis: bool = False


class CaptionStyle(BaseModel):
    font: str = "Montserrat ExtraBold"
    size_px: int = Field(default=84, ge=24, le=200)
    base_color: str = "#FFFFFF"
    active_color: str = "#FFE600"  # yellow; use #39FF14 for green
    outline_color: str = "#000000"
    outline_px: int = Field(default=6, ge=0, le=20)
    position_y: float = Field(default=0.62, ge=0, le=1, description="vertical centre of the caption block, fraction of output height")
    words_per_group: int = Field(default=3, ge=1, le=6)
    max_lines: int = Field(default=2, ge=1, le=3)


class CameraKeyframe(BaseModel):
    t: float = Field(ge=0)
    cx: float = Field(ge=0, le=1)
    cy: float = Field(ge=0, le=1)
    zoom: float = Field(default=1.0, ge=1.0, le=2.5)


class Camera(BaseModel):
    mode: Literal["static_center", "face_track"] = "static_center"
    keyframes: list[CameraKeyframe] = Field(default_factory=list)


class SafeZone(BaseModel):
    """Fractions of output height reserved for platform UI (TikTok/Reels/Shorts)."""
    top: float = Field(default=0.12, ge=0, lt=0.5)
    bottom: float = Field(default=0.22, ge=0, lt=0.5)


class Layout(BaseModel):
    type: Literal["single", "split_vertical"] = "single"
    safe_zone: SafeZone = Field(default_factory=SafeZone)
    facecam_region: Region | None = None  # split_vertical only
    gameplay_region: Region | None = None  # split_vertical only
    facecam_height: float = Field(default=0.35, gt=0.1, lt=0.6, description="top share of output height")


class Transition(BaseModel):
    type: Literal["cut", "fade", "dip_to_black"] = "cut"
    out_time: float = Field(ge=0)
    duration: float = Field(default=0.0, ge=0, le=1.0)


class MusicPlan(BaseModel):
    object_key: str
    volume_db: float = Field(default=-22.0, le=0)
    duck_db: float = Field(default=-12.0, le=0)


class AudioPlan(BaseModel):
    loudnorm_lufs: float = Field(default=-14.0, ge=-24, le=-9)
    true_peak_db: float = Field(default=-1.5, le=0)
    denoise: bool = False
    music: MusicPlan | None = None


class Watermark(BaseModel):
    anchor: Literal["top_left", "top_right", "bottom_left", "bottom_right", "center"] = "top_right"
    margin: float = Field(default=0.04, ge=0, le=0.2)
    opacity: float = Field(default=0.85, gt=0, le=1)
    scale: float = Field(default=0.18, gt=0, le=0.5, description="watermark width as fraction of output width")


class OutputConfig(BaseModel):
    width: int = 1080
    height: int = 1920
    codec: str = "libx264"
    preset: str = "fast"
    crf: int = Field(default=20, ge=0, le=51)
    audio_codec: str = "aac"
    audio_bitrate_k: int = 160


class ClipMeta(BaseModel):
    title: str
    reason: str = ""
    score: float = 0.0
    source: Literal["gemini", "local"] = "local"
    first_sentence: int
    last_sentence: int
    notes: list[str] = Field(default_factory=list)  # degraded paths, trims, fallbacks


class EDL(BaseModel):
    version: int = EDL_VERSION
    preset_type: Literal["talking_head", "gaming", "vlog"]
    clip: ClipMeta
    source: SourceInfo
    segments: list[Segment]
    removed_silences: list[RemovedSilence] = Field(default_factory=list)
    captions: list[CaptionWord] = Field(default_factory=list)
    caption_style: CaptionStyle = Field(default_factory=CaptionStyle)
    camera: Camera = Field(default_factory=Camera)
    layout: Layout = Field(default_factory=Layout)
    scene_cuts: list[float] = Field(default_factory=list, description="output-time scene boundaries inside the clip")
    transitions: list[Transition] = Field(default_factory=list)
    audio: AudioPlan = Field(default_factory=AudioPlan)
    watermark: Watermark | None = None
    output: OutputConfig = Field(default_factory=OutputConfig)

    @property
    def output_duration(self) -> float:
        return self.segments[-1].out_out if self.segments else 0.0
