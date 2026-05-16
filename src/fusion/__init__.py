"""CC Decision Engine — Goal 3 of the intelligent CC suggestion pipeline."""

from src.fusion.engine import (
    AudioSignal,
    CCDecision,
    FusionConfig,
    VisualSignal,
    batch_decide,
    decide,
)

__all__ = [
    "AudioSignal",
    "VisualSignal",
    "CCDecision",
    "FusionConfig",
    "decide",
    "batch_decide",
]
