import pytest

from src.config import FusionConfig
from src.fusion.engine import DecisionEngine
from src.models import AudioEvent, ReactionSignal


@pytest.fixture
def engine(fusion_config):
    return DecisionEngine(fusion_config)


def _make_signal(label, confidence, motion, face, category="social"):
    ev = AudioEvent(label=label, confidence=confidence, start=1.0, end=2.0, category=category)
    return ReactionSignal(event=ev, motion_score=motion, face_shift_score=face, frame_count=5)


def test_high_impact_accepted_without_visual_reaction(engine):
    signal = _make_signal("Gunshot, gunfire", 0.90, 0.0, 0.0, category="high_impact")
    result = engine.decide(signal, index=1)
    assert result is not None
    assert result.reason == "high-impact-audio"


def test_ambient_with_low_visual_rejected(engine):
    # ambient: audio_w=0.30, visual_w=0.70
    # score = 0.30*0.40 + 0.70*0.05 = 0.12 + 0.035 = 0.155 < 0.50
    signal = _make_signal("Music", 0.40, 0.05, 0.05, category="ambient")
    result = engine.decide(signal, index=1)
    assert result is None


def test_social_event_with_reaction_accepted(engine):
    # social: audio_w=0.55, visual_w=0.45
    # score = 0.55*0.80 + 0.45*0.70 = 0.44 + 0.315 = 0.755 > 0.50
    signal = _make_signal("Laughter", 0.80, 0.70, 0.70, category="social")
    result = engine.decide(signal, index=1)
    assert result is not None
    assert result.text == "[laughter]"


def test_interactive_needs_visual_confirmation(engine):
    # interactive: audio_w=0.45, visual_w=0.55
    # score = 0.45*0.70 + 0.55*0.10 = 0.315 + 0.055 = 0.37 < 0.50
    signal = _make_signal("Doorbell", 0.70, 0.10, 0.10, category="interactive")
    result = engine.decide(signal, index=1)
    assert result is None


def test_decision_score_capped_at_one(engine):
    signal = _make_signal("Gunshot, gunfire", 1.0, 1.0, 1.0, category="high_impact")
    result = engine.decide(signal, index=1)
    assert result is not None
    assert result.decision_score <= 1.0


def test_batch_decide_filters_correctly(engine):
    accepted = _make_signal("Gunshot, gunfire", 0.90, 0.8, 0.8, category="high_impact")
    rejected = _make_signal("Music", 0.40, 0.05, 0.05, category="ambient")
    results = engine.batch_decide([accepted, rejected])
    assert len(results) == 1
    assert results[0].label == "Gunshot, gunfire"


def test_batch_decide_indexes_correctly(engine):
    signals = [
        _make_signal("Laughter", 0.80, 0.7, 0.7, category="social"),
        _make_signal("Applause", 0.75, 0.6, 0.6, category="social"),
    ]
    results = engine.batch_decide(signals)
    assert results[0].index == 1
    assert results[1].index == 2
