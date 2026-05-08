from unittest.mock import MagicMock, patch

import pytest

from src.config import Config
from src.models import AudioEvent, CaptionSuggestion, PipelineResult, ReactionSignal
from src.pipeline import CCPipeline


def _make_event(label="Laughter", confidence=0.80, start=5.0, end=6.0, category="social"):
    return AudioEvent(label=label, confidence=confidence, start=start, end=end, category=category)


def _make_signal(event, motion=0.7, face=0.5):
    return ReactionSignal(event=event, motion_score=motion, face_shift_score=face, frame_count=5)


def _make_suggestion(event):
    return CaptionSuggestion(
        label=event.label, text="[laughter]", start=event.start, end=event.end,
        audio_confidence=event.confidence, reaction_confidence=0.6,
        decision_score=0.7, reason="audio+visual", index=1,
    )


@pytest.fixture
def pipeline():
    return CCPipeline(Config())


def test_pipeline_run_produces_output_files(pipeline, tmp_path):
    fake_video = tmp_path / "clip.mp4"
    fake_video.write_bytes(b"dummy")

    event = _make_event()
    signal = _make_signal(event)
    suggestion = _make_suggestion(event)

    with patch.object(pipeline._audio_extractor, "extract", return_value="/tmp/audio.wav"):
        with patch.object(pipeline._audio_detector, "detect", return_value=[event]):
            with patch.object(pipeline._visual_analyzer, "analyze", return_value=signal):
                with patch.object(pipeline._decision_engine, "batch_decide", return_value=[suggestion]):
                    result = pipeline.run(str(fake_video), output_dir=str(tmp_path))

    assert (tmp_path / "clip_cc.srt").exists()
    assert (tmp_path / "clip_cc.sls").exists()
    assert result.total_events_detected == 1
    assert result.total_events_accepted == 1


def test_pipeline_run_caps_suggestions(pipeline, tmp_path):
    fake_video = tmp_path / "clip.mp4"
    fake_video.write_bytes(b"dummy")

    events = [_make_event(start=float(i), end=float(i + 1)) for i in range(5)]
    signals = [_make_signal(ev) for ev in events]
    suggestions = [_make_suggestion(ev) for ev in events]
    # Override max to 3
    pipeline.config.max_suggestions = 3

    with patch.object(pipeline._audio_extractor, "extract", return_value="/tmp/audio.wav"):
        with patch.object(pipeline._audio_detector, "detect", return_value=events):
            with patch.object(pipeline._visual_analyzer, "analyze", side_effect=signals):
                with patch.object(pipeline._decision_engine, "batch_decide", return_value=suggestions):
                    result = pipeline.run(str(fake_video), output_dir=str(tmp_path))

    assert result.total_events_accepted == 3


def test_pipeline_cleans_up_temp_audio(pipeline, tmp_path):
    fake_video = tmp_path / "clip.mp4"
    fake_video.write_bytes(b"dummy")
    fake_audio = tmp_path / "audio.wav"
    fake_audio.write_bytes(b"")

    with patch.object(pipeline._audio_extractor, "extract", return_value=str(fake_audio)):
        with patch.object(pipeline._audio_detector, "detect", return_value=[]):
            with patch.object(pipeline._decision_engine, "batch_decide", return_value=[]):
                pipeline.run(str(fake_video), output_dir=str(tmp_path))

    assert not fake_audio.exists()
