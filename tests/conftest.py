import pytest
from src.config import AudioConfig, Config, FusionConfig, VisualConfig
from src.models import AudioEvent, CaptionSuggestion, PipelineResult, ReactionSignal


@pytest.fixture
def audio_config():
    return AudioConfig(confidence_threshold=0.35, merge_gap=1.0)


@pytest.fixture
def visual_config():
    return VisualConfig(reaction_window_start=0.3, reaction_window_end=1.5, frames_per_window=5)


@pytest.fixture
def fusion_config():
    return FusionConfig(decision_threshold=0.50, high_impact_boost=0.12)


@pytest.fixture
def default_config():
    return Config()


@pytest.fixture
def gunshot_event():
    return AudioEvent(
        label="Gunshot, gunfire",
        confidence=0.92,
        start=10.0,
        end=11.0,
        category="high_impact",
    )


@pytest.fixture
def music_event():
    return AudioEvent(
        label="Music",
        confidence=0.60,
        start=20.0,
        end=22.0,
        category="ambient",
    )


@pytest.fixture
def laughter_event():
    return AudioEvent(
        label="Laughter",
        confidence=0.75,
        start=5.0,
        end=6.0,
        category="social",
    )


@pytest.fixture
def gunshot_signal(gunshot_event):
    return ReactionSignal(
        event=gunshot_event,
        motion_score=0.8,
        face_shift_score=0.6,
        frame_count=5,
    )


@pytest.fixture
def music_signal(music_event):
    return ReactionSignal(
        event=music_event,
        motion_score=0.1,
        face_shift_score=0.05,
        frame_count=5,
    )
