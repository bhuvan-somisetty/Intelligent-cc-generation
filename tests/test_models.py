from src.models import AudioEvent, ReactionSignal


def test_reaction_confidence_weights(gunshot_event):
    signal = ReactionSignal(
        event=gunshot_event,
        motion_score=1.0,
        face_shift_score=0.0,
        frame_count=5,
    )
    assert signal.reaction_confidence == pytest.approx(0.6)


def test_reaction_confidence_combined(gunshot_event):
    signal = ReactionSignal(
        event=gunshot_event,
        motion_score=0.5,
        face_shift_score=0.5,
        frame_count=5,
    )
    assert signal.reaction_confidence == pytest.approx(0.5)


def test_audio_event_defaults():
    ev = AudioEvent(label="Music", confidence=0.7, start=0.0, end=1.0)
    assert ev.category == "ambient"


import pytest
