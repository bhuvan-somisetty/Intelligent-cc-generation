from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.audio.detector import YAMNetDetector
from src.config import AudioConfig
from src.models import AudioEvent


@pytest.fixture
def detector(audio_config):
    return YAMNetDetector(audio_config)


def _make_patch_scores(class_idx: int, confidence: float, n_classes: int = 521) -> np.ndarray:
    scores = np.zeros(n_classes, dtype=np.float32)
    scores[class_idx] = confidence
    return scores


def _build_mock_yamnet(class_names, patch_scores_list):
    """Return a callable mock for the TF Hub model."""
    scores_np = np.stack(patch_scores_list)
    scores_mock = MagicMock()
    scores_mock.numpy.return_value = scores_np
    mock_model = MagicMock()
    mock_model.return_value = (scores_mock, None, None)
    return mock_model


def _mock_librosa(waveform):
    """Return a sys.modules patch for librosa that yields a fixed waveform."""
    mock_lib = MagicMock()
    mock_lib.load.return_value = (waveform, 16000)
    return patch.dict("sys.modules", {"librosa": mock_lib})


def test_detect_returns_empty_for_all_speech(detector, tmp_path):
    audio_file = tmp_path / "audio.wav"
    audio_file.write_bytes(b"")

    class_names = ["Speech"] + [f"class_{i}" for i in range(520)]
    patch_scores = [_make_patch_scores(0, 0.9)]

    waveform = np.zeros(16000, dtype=np.float32)
    detector._class_names = class_names
    detector._model = _build_mock_yamnet(class_names, patch_scores)

    with _mock_librosa(waveform):
        result = detector.detect(str(audio_file))

    assert result == []


def test_detect_filters_low_confidence(detector, tmp_path):
    audio_file = tmp_path / "audio.wav"
    class_names = ["Gunshot, gunfire"] + [f"class_{i}" for i in range(520)]
    patch_scores = [_make_patch_scores(0, 0.10)]  # below threshold

    detector._class_names = class_names
    detector._model = _build_mock_yamnet(class_names, patch_scores)

    with _mock_librosa(np.zeros(16000, dtype=np.float32)):
        result = detector.detect(str(audio_file))

    assert result == []


def test_detect_accepts_high_confidence_non_speech(detector, tmp_path):
    audio_file = tmp_path / "audio.wav"
    class_names = ["Gunshot, gunfire"] + [f"class_{i}" for i in range(520)]
    patch_scores = [_make_patch_scores(0, 0.90)]

    detector._class_names = class_names
    detector._model = _build_mock_yamnet(class_names, patch_scores)

    with _mock_librosa(np.zeros(16000, dtype=np.float32)):
        result = detector.detect(str(audio_file))

    assert len(result) == 1
    assert result[0].label == "Gunshot, gunfire"
    assert result[0].confidence == pytest.approx(0.90)


def test_merge_adjacent_same_label(detector):
    events = [
        AudioEvent("Music", 0.7, 0.0, 0.96, "ambient"),
        AudioEvent("Music", 0.8, 1.0, 1.96, "ambient"),  # gap = 0.04 < merge_gap=1.0
    ]
    merged = detector._merge_adjacent(events)
    assert len(merged) == 1
    assert merged[0].confidence == pytest.approx(0.8)
    assert merged[0].start == pytest.approx(0.0)
    assert merged[0].end == pytest.approx(1.96)


def test_merge_adjacent_different_labels(detector):
    events = [
        AudioEvent("Music", 0.7, 0.0, 0.96, "ambient"),
        AudioEvent("Laughter", 0.8, 1.0, 1.96, "social"),
    ]
    merged = detector._merge_adjacent(events)
    assert len(merged) == 2


def test_merge_adjacent_large_gap(detector):
    events = [
        AudioEvent("Music", 0.7, 0.0, 0.96, "ambient"),
        AudioEvent("Music", 0.8, 3.0, 3.96, "ambient"),  # gap = 2.04 > merge_gap=1.0
    ]
    merged = detector._merge_adjacent(events)
    assert len(merged) == 2
