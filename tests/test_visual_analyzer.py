from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.config import VisualConfig
from src.models import AudioEvent, ReactionSignal
from src.visual.analyzer import ReactionAnalyzer
from src.visual.frame_extractor import FrameExtractor


@pytest.fixture
def visual_config():
    return VisualConfig(
        reaction_window_start=0.3,
        reaction_window_end=1.5,
        frames_per_window=3,
        motion_scale=2.0,
    )


@pytest.fixture
def analyzer(visual_config):
    return ReactionAnalyzer(visual_config)


@pytest.fixture
def sample_event():
    return AudioEvent("Gunshot, gunfire", 0.9, 5.0, 6.0, "high_impact")


def _gray_frame(h=120, w=160):
    return np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)


def test_analyze_returns_zero_scores_with_no_frames(analyzer, sample_event):
    with patch.object(FrameExtractor, "extract_reaction_frames", return_value=[]):
        result = analyzer.analyze("dummy.mp4", sample_event)
    assert result.motion_score == 0.0
    assert result.face_shift_score == 0.0
    assert result.frame_count == 0


def test_analyze_returns_zero_scores_with_single_frame(analyzer, sample_event):
    frames = [_gray_frame()]
    with patch.object(FrameExtractor, "extract_reaction_frames", return_value=frames):
        result = analyzer.analyze("dummy.mp4", sample_event)
    assert result.motion_score == 0.0
    assert result.face_shift_score == 0.0


def test_analyze_computes_motion_score(analyzer, sample_event):
    frames = [_gray_frame() for _ in range(3)]
    mock_cv2 = MagicMock()
    mock_cv2.COLOR_BGR2GRAY = 6
    mock_cv2.cvtColor.return_value = np.zeros((120, 160), dtype=np.uint8)
    flow = np.ones((120, 160, 2), dtype=np.float32) * 0.5
    mock_cv2.calcOpticalFlowFarneback.return_value = flow

    with patch.object(FrameExtractor, "extract_reaction_frames", return_value=frames):
        with patch.object(analyzer, "_face_shift_score", return_value=0.0):
            with patch.dict("sys.modules", {"cv2": mock_cv2}):
                result = analyzer.analyze("dummy.mp4", sample_event)
    assert result.motion_score >= 0.0
    assert result.motion_score <= 1.0


def test_analyze_caps_scores_at_one(analyzer, sample_event):
    frames = [_gray_frame() for _ in range(3)]
    with patch.object(FrameExtractor, "extract_reaction_frames", return_value=frames):
        with patch.object(analyzer, "_optical_flow_score", return_value=5.0):
            with patch.object(analyzer, "_face_shift_score", return_value=5.0):
                result = analyzer.analyze("dummy.mp4", sample_event)
    assert result.motion_score == pytest.approx(1.0)
    assert result.face_shift_score == pytest.approx(1.0)


def test_haar_fallback_returns_zero_without_faces(analyzer):
    blank = np.zeros((120, 160, 3), dtype=np.uint8)
    frames = [blank, blank, blank]

    mock_cv2 = MagicMock()
    mock_cv2.COLOR_BGR2GRAY = 6
    mock_cv2.cvtColor.return_value = np.zeros((120, 160), dtype=np.uint8)
    mock_cascade = MagicMock()
    mock_cascade.detectMultiScale.return_value = []
    mock_cv2.CascadeClassifier.return_value = mock_cascade
    mock_cv2.data.haarcascades = ""

    with patch.dict("sys.modules", {"cv2": mock_cv2}):
        score = analyzer._haar_face_shift(frames)
    assert score == 0.0
