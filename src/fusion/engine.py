from typing import Dict, List, Optional, Tuple

from ..audio.labels import get_cc_text
from ..config import FusionConfig
from ..models import AudioEvent, CaptionSuggestion, ReactionSignal

# Per-category (audio_weight, visual_weight) tuples.
# High-impact events prioritise audio confidence; interactive events require visual confirmation.
_CATEGORY_WEIGHTS: Dict[str, Tuple[float, float]] = {
    "high_impact":  (0.85, 0.15),
    "social":       (0.55, 0.45),
    "interactive":  (0.45, 0.55),
    "ambient":      (0.30, 0.70),
}


class DecisionEngine:
    """Goal 3 (decision): combines audio + visual scores and applies CC/no-CC threshold."""

    def __init__(self, config: FusionConfig):
        self.config = config

    def decide(self, signal: ReactionSignal, index: int = 1) -> Optional[CaptionSuggestion]:
        event = signal.event
        audio_w, visual_w = _CATEGORY_WEIGHTS.get(event.category, (0.55, 0.45))

        score = audio_w * event.confidence + visual_w * signal.reaction_confidence

        is_high_impact = any(
            kw in event.label.lower() for kw in self.config.high_impact_labels
        )
        if is_high_impact:
            score += self.config.high_impact_boost

        if score < self.config.decision_threshold:
            return None

        reason = (
            "high-impact-audio"
            if is_high_impact and signal.reaction_confidence < 0.3
            else "audio+visual"
        )

        return CaptionSuggestion(
            label=event.label,
            text=get_cc_text(event.label),
            start=event.start,
            end=event.end,
            audio_confidence=event.confidence,
            reaction_confidence=signal.reaction_confidence,
            decision_score=min(score, 1.0),
            reason=reason,
            index=index,
        )

    def batch_decide(self, signals: List[ReactionSignal]) -> List[CaptionSuggestion]:
        suggestions: List[CaptionSuggestion] = []
        for i, signal in enumerate(signals):
            result = self.decide(signal, index=i + 1)
            if result is not None:
                suggestions.append(result)
        return suggestions
