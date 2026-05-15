"""Tests for src.audio.detector — all ML calls are mocked."""

from __future__ import annotations

import sys
from types import ModuleType
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.audio.detector import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    AudioEvent,
    SoundEventDetector,
    _merge_adjacent,
)


def _mock_soundfile_module(waveform: np.ndarray, sr: int) -> ModuleType:
    """Return a fake soundfile module whose read() returns (waveform, sr)."""
    sf = ModuleType("soundfile")
    sf.read = MagicMock(return_value=(waveform, sr))  # type: ignore[attr-defined]
    return sf


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ev(label: str, start: float, end: float, conf: float = 0.8) -> AudioEvent:
    return AudioEvent(label=label, start_s=start, end_s=end, confidence=conf)


def _make_detector() -> SoundEventDetector:
    return SoundEventDetector(confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD)


def _patch_detector(detector: SoundEventDetector, class_names: list[str], scores_array: np.ndarray):
    """Inject a fake loaded model into *detector* without hitting TF-Hub."""
    fake_model = MagicMock()
    fake_scores = MagicMock()
    fake_scores.numpy.return_value = scores_array
    fake_model.return_value = (fake_scores, None, None)
    detector._model = fake_model
    detector._class_names = class_names


# ---------------------------------------------------------------------------
# _merge_adjacent
# ---------------------------------------------------------------------------

class TestMergeAdjacent:
    def test_empty_returns_empty(self):
        assert _merge_adjacent([]) == []

    def test_single_event_unchanged(self):
        ev = _ev("[alarm]", 0.0, 0.48)
        assert _merge_adjacent([ev]) == [ev]

    def test_different_labels_not_merged(self):
        events = [_ev("[alarm]", 0.0, 0.48), _ev("[explosion]", 0.5, 0.96)]
        result = _merge_adjacent(events)
        assert len(result) == 2

    def test_same_label_within_gap_merged(self):
        events = [_ev("[alarm]", 0.0, 0.48), _ev("[alarm]", 0.6, 1.08)]
        result = _merge_adjacent(events)
        assert len(result) == 1
        assert result[0].start_s == pytest.approx(0.0)
        assert result[0].end_s == pytest.approx(1.08)

    def test_same_label_beyond_gap_not_merged(self):
        events = [_ev("[alarm]", 0.0, 0.48), _ev("[alarm]", 2.0, 2.48)]
        assert len(_merge_adjacent(events)) == 2

    def test_merge_keeps_max_confidence(self):
        events = [_ev("[alarm]", 0.0, 0.48, conf=0.6), _ev("[alarm]", 0.5, 0.96, conf=0.9)]
        result = _merge_adjacent(events)
        assert result[0].confidence == pytest.approx(0.9)

    def test_chain_of_three_merged(self):
        events = [
            _ev("[siren]", 0.0, 0.48),
            _ev("[siren]", 0.5, 0.96),
            _ev("[siren]", 1.0, 1.44),
        ]
        result = _merge_adjacent(events)
        assert len(result) == 1
        assert result[0].end_s == pytest.approx(1.44)


# ---------------------------------------------------------------------------
# SoundEventDetector.detect
# ---------------------------------------------------------------------------

def _run_detect(detector: SoundEventDetector, waveform: np.ndarray, sr: int) -> list[AudioEvent]:
    """Call detector.detect with soundfile mocked at sys.modules level."""
    fake_sf = _mock_soundfile_module(waveform, sr)
    with patch.dict(sys.modules, {"soundfile": fake_sf}):
        return detector.detect("fake.wav")


class TestSoundEventDetectorDetect:
    def test_speech_event_suppressed(self):
        detector = _make_detector()
        # frame 0: "Speech" at 0.9 confidence → suppressed
        # frame 1: "Gunshot, gunfire" at 0.8 confidence → kept
        _patch_detector(
            detector,
            class_names=["Speech", "Gunshot, gunfire"],
            scores_array=np.array([[0.9, 0.1], [0.1, 0.8]]),
        )
        events = _run_detect(detector, np.zeros(16000, dtype="float32"), 16000)
        assert len(events) == 1
        assert events[0].label == "[gunshot]"

    def test_low_confidence_filtered(self):
        detector = _make_detector()
        # confidence 0.2 < threshold 0.35 → no events
        _patch_detector(
            detector,
            class_names=["Explosion"],
            scores_array=np.array([[0.2]]),
        )
        events = _run_detect(detector, np.zeros(16000, dtype="float32"), 16000)
        assert events == []

    def test_wrong_sample_rate_raises(self):
        detector = _make_detector()
        detector._model = MagicMock()
        detector._class_names = []
        with pytest.raises(ValueError, match="16 kHz"):
            _run_detect(detector, np.zeros(22050, dtype="float32"), 22050)

    def test_india_label_preserved(self):
        detector = _make_detector()
        _patch_detector(
            detector,
            class_names=["Fireworks"],
            scores_array=np.array([[0.85]]),
        )
        events = _run_detect(detector, np.zeros(16000, dtype="float32"), 16000)
        assert events[0].label == "[firecrackers]"

    def test_adjacent_events_merged(self):
        detector = _make_detector()
        # Two consecutive frames with the same label → merged into one event
        _patch_detector(
            detector,
            class_names=["Alarm"],
            scores_array=np.array([[0.8], [0.75]]),
        )
        events = _run_detect(detector, np.zeros(16000, dtype="float32"), 16000)
        assert len(events) == 1
        assert events[0].confidence == pytest.approx(0.8)

    def test_event_timestamps_are_correct(self):
        detector = _make_detector()
        # frame index 2 → start_s = 2 * 0.48 = 0.96
        scores = np.zeros((3, 1), dtype="float32")
        scores[2, 0] = 0.9
        _patch_detector(detector, class_names=["Explosion"], scores_array=scores)
        events = _run_detect(detector, np.zeros(16000, dtype="float32"), 16000)
        assert len(events) == 1
        assert events[0].start_s == pytest.approx(0.96)

    def test_multiple_different_events(self):
        detector = _make_detector()
        # frame 0: Gunshot, frame 3: Applause (gap > merge threshold)
        scores = np.zeros((4, 2), dtype="float32")
        scores[0, 0] = 0.9   # Gunshot
        scores[3, 1] = 0.75  # Applause
        _patch_detector(detector, class_names=["Gunshot, gunfire", "Applause"], scores_array=scores)
        events = _run_detect(detector, np.zeros(16000, dtype="float32"), 16000)
        assert len(events) == 2
        labels = {ev.label for ev in events}
        assert labels == {"[gunshot]", "[applause]"}
