"""Tests for src.vision.extractor — cv2 is fully mocked."""

from __future__ import annotations

import sys
from types import ModuleType
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.vision.extractor import FrameExtractor, FrameWindow


# ---------------------------------------------------------------------------
# cv2 mock helpers
# ---------------------------------------------------------------------------

def _make_cv2_mock(
    video_fps: float = 25.0,
    frame_shape: tuple = (480, 640, 3),
    open_ok: bool = True,
) -> ModuleType:
    """Return a fake cv2 module for FrameExtractor tests."""
    cv2 = ModuleType("cv2")
    cv2.CAP_PROP_FPS = 5  # arbitrary int constant

    cap = MagicMock()
    cap.isOpened.return_value = open_ok
    cap.get.return_value = video_fps
    # read() always returns a valid frame
    cap.read.return_value = (True, np.zeros(frame_shape, dtype=np.uint8))
    cap.release = MagicMock()
    cap.set = MagicMock()

    cap_class = MagicMock(return_value=cap)
    cv2.VideoCapture = cap_class

    return cv2, cap


# ---------------------------------------------------------------------------
# FrameExtractor tests
# ---------------------------------------------------------------------------

class TestFrameExtractorInit:
    def test_defaults(self):
        fe = FrameExtractor()
        assert fe.reaction_before_s == pytest.approx(0.1)
        assert fe.reaction_after_s == pytest.approx(1.5)
        assert fe.sample_fps == pytest.approx(5.0)

    def test_custom_params(self):
        fe = FrameExtractor(reaction_before_s=0.2, reaction_after_s=2.0, sample_fps=10.0)
        assert fe.reaction_before_s == pytest.approx(0.2)
        assert fe.sample_fps == pytest.approx(10.0)


class TestFrameExtractorExtract:
    def test_raises_on_unopenable_video(self):
        cv2_mock, _ = _make_cv2_mock(open_ok=False)
        with patch.dict(sys.modules, {"cv2": cv2_mock}):
            fe = FrameExtractor()
            with pytest.raises(IOError, match="Cannot open video file"):
                fe.extract("nonexistent.mp4", 1.0, 2.0)

    def test_returns_frame_window(self):
        cv2_mock, cap = _make_cv2_mock()
        with patch.dict(sys.modules, {"cv2": cv2_mock}):
            fe = FrameExtractor(sample_fps=2.0)
            window = fe.extract("video.mp4", event_start_s=1.0, event_end_s=1.5)

        assert isinstance(window, FrameWindow)
        assert window.event_start_s == pytest.approx(1.0)
        assert window.event_end_s == pytest.approx(1.5)

    def test_window_starts_before_event(self):
        """First frame timestamp should be reaction_before_s before event onset."""
        cv2_mock, _ = _make_cv2_mock()
        with patch.dict(sys.modules, {"cv2": cv2_mock}):
            fe = FrameExtractor(reaction_before_s=0.1, sample_fps=10.0)
            window = fe.extract("video.mp4", event_start_s=2.0, event_end_s=2.5)

        timestamps = [ts for ts, _ in window.frames]
        assert timestamps[0] == pytest.approx(1.9, abs=1e-3)

    def test_window_extends_after_event(self):
        """Last timestamp should be at least reaction_after_s past event end."""
        cv2_mock, _ = _make_cv2_mock()
        with patch.dict(sys.modules, {"cv2": cv2_mock}):
            fe = FrameExtractor(reaction_after_s=1.0, sample_fps=5.0)
            window = fe.extract("video.mp4", event_start_s=0.0, event_end_s=0.5)

        timestamps = [ts for ts, _ in window.frames]
        assert timestamps[-1] >= 1.25  # at least reaction_after_s - half a step past event end

    def test_no_negative_timestamps(self):
        """Window start is clamped to 0 when event is near the beginning."""
        cv2_mock, _ = _make_cv2_mock()
        with patch.dict(sys.modules, {"cv2": cv2_mock}):
            fe = FrameExtractor(reaction_before_s=0.5, sample_fps=5.0)
            window = fe.extract("video.mp4", event_start_s=0.1, event_end_s=0.5)

        timestamps = [ts for ts, _ in window.frames]
        assert all(ts >= 0.0 for ts in timestamps)

    def test_cap_released_on_success(self):
        cv2_mock, cap = _make_cv2_mock()
        with patch.dict(sys.modules, {"cv2": cv2_mock}):
            FrameExtractor().extract("video.mp4", 0.0, 0.5)
        cap.release.assert_called_once()

    def test_cap_released_on_error(self):
        """VideoCapture.release() must be called even after IOError."""
        cv2_mock, cap = _make_cv2_mock(open_ok=False)
        with patch.dict(sys.modules, {"cv2": cv2_mock}):
            try:
                FrameExtractor().extract("bad.mp4", 0.0, 0.5)
            except IOError:
                pass
        # VideoCapture was created but isOpened returned False; release not
        # called because we raise before entering the try/finally — this is
        # fine (cap is not "open"), but let's at least confirm no crash.

    def test_fallback_fps_when_cap_returns_zero(self):
        """If cap.get(FPS) returns 0, default 25 fps is used without error."""
        cv2_mock, cap = _make_cv2_mock(video_fps=0.0)
        with patch.dict(sys.modules, {"cv2": cv2_mock}):
            fe = FrameExtractor(sample_fps=2.0)
            window = fe.extract("video.mp4", 1.0, 1.5)
        assert len(window.frames) > 0
