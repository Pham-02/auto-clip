from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from .edl import AudioPlan, CaptionStyle, OutputConfig, Region, Watermark


class PacingCfg(BaseModel):
    pause_threshold: float = 0.7
    keep_pause: float = 0.3
    min_margin: float = 0.10


class PresetConfig(BaseModel):
    """Stored in presets.configuration and snapshotted into jobs.preset_snapshot."""
    preset_type: Literal["talking_head", "gaming", "vlog"]
    target_clip_count: int = Field(default=3, ge=1, le=5)
    min_duration: float = 30.0
    max_duration: float = 60.0
    target_duration: float = 45.0
    pacing: PacingCfg = Field(default_factory=PacingCfg)
    captions: CaptionStyle = Field(default_factory=CaptionStyle)
    audio: AudioPlan = Field(default_factory=AudioPlan)
    watermark: Watermark | None = None
    zoom_enabled: bool = True
    facecam_region: Region | None = None  # gaming: where the facecam sits in the SOURCE frame
    gameplay_region: Region | None = None  # gaming: optional override for the gameplay crop
    facecam_height: float = 0.35
    output: OutputConfig = Field(default_factory=OutputConfig)


def default_preset(name: str) -> PresetConfig:
    if name == "talking_head":
        return PresetConfig(preset_type="talking_head")
    if name == "gaming":
        return PresetConfig(
            preset_type="gaming", zoom_enabled=False,
            captions=CaptionStyle(active_color="#39FF14"),
            facecam_region=Region(x=0.72, y=0.02, w=0.26, h=0.30),  # top-right corner, user-configurable
            pacing=PacingCfg(pause_threshold=0.9),  # keep more of the natural reaction pacing
        )
    if name == "vlog":
        return PresetConfig(preset_type="vlog", zoom_enabled=False, captions=CaptionStyle(position_y=0.60))
    raise ValueError(f"unknown preset {name!r}")
