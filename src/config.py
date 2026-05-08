from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class AudioConfig:
    sample_rate: int = 16000
    patch_duration: float = 0.96
    confidence_threshold: float = 0.35
    merge_gap: float = 1.0


@dataclass
class VisualConfig:
    reaction_window_start: float = 0.3
    reaction_window_end: float = 1.5
    frames_per_window: int = 5
    motion_scale: float = 2.0


@dataclass
class FusionConfig:
    decision_threshold: float = 0.50
    high_impact_boost: float = 0.12
    high_impact_labels: Tuple[str, ...] = (
        "alarm", "explosion", "glass", "gunshot", "scream", "siren", "fireworks"
    )


@dataclass
class Config:
    audio: AudioConfig = field(default_factory=AudioConfig)
    visual: VisualConfig = field(default_factory=VisualConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    max_suggestions: int = 50
