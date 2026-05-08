from dataclasses import dataclass, field
from typing import List


@dataclass
class AudioEvent:
    label: str
    confidence: float
    start: float
    end: float
    category: str = "ambient"


@dataclass
class ReactionSignal:
    event: AudioEvent
    motion_score: float
    face_shift_score: float
    frame_count: int

    @property
    def reaction_confidence(self) -> float:
        return 0.6 * self.motion_score + 0.4 * self.face_shift_score


@dataclass
class CaptionSuggestion:
    label: str
    text: str
    start: float
    end: float
    audio_confidence: float
    reaction_confidence: float
    decision_score: float
    reason: str
    index: int = 0


@dataclass
class PipelineResult:
    video_path: str
    suggestions: List[CaptionSuggestion] = field(default_factory=list)
    total_events_detected: int = 0
    total_events_accepted: int = 0
    processing_time: float = 0.0
