"""Tests for src.vision.reaction — cv2 and mediapipe are fully mocked."""

from __future__ import annotations

import math
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.vision.extractor import FrameWindow
from src.vision.reaction import (
    ReactionDetector,
    ReactionResult,
    _MOTION_SCALE,
    _W_HEAD,
    _W_MOTION,
    _W_MOUTH,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _blank_frame(h: int = 480, w: int = 640) -> np.ndarray:
    return np.zeros((h, w, 3), dtype=np.uint8)


def _window(frames_ts: list[float], event_start: float = 1.0, event_end: float = 1.5) -> FrameWindow:
    return FrameWindow(
        event_start_s=event_start,
        event_end_s=event_end,
        frames=[(ts, _blank_frame()) for ts in frames_ts],
    )


def _make_cv2_mock(flow_magnitude: float = 0.0) -> ModuleType:
    """Return a fake cv2 module.

    *flow_magnitude* is the per-pixel optical-flow magnitude returned by
    calcOpticalFlowFarneback for every pair of frames.
    """
    cv2 = ModuleType("cv2")
    cv2.COLOR_BGR2GRAY = 6
    cv2.COLOR_BGR2RGB = 4

    cv2.cvtColor = MagicMock(side_effect=lambda img, *_: img[:, :, 0] if img.ndim == 3 else img)

    # Fake optical flow returns a (H, W, 2) array with constant magnitude.
    angle = math.pi / 4  # 45° — gives equal x and y components
    vx = flow_magnitude * math.cos(angle)
    vy = flow_magnitude * math.sin(angle)

    def fake_flow(g1, g2, *args, **kwargs):
        h, w = g1.shape[:2] if g1.ndim >= 2 else (480, 640)
        arr = np.zeros((h, w, 2), dtype=np.float32)
        arr[:, :, 0] = vx
        arr[:, :, 1] = vy
        return arr

    cv2.calcOpticalFlowFarneback = MagicMock(side_effect=fake_flow)

    # cartToPolar: return actual magnitude from x/y arrays
    def fake_cart_to_polar(x, y, *args, **kwargs):
        mag = np.sqrt(x ** 2 + y ** 2)
        ang = np.arctan2(y, x)
        return mag, ang

    cv2.cartToPolar = MagicMock(side_effect=fake_cart_to_polar)

    return cv2


def _make_mediapipe_mock(
    detect_face: bool = True,
    nose_positions: list[tuple[float, float]] | None = None,
    mouth_open_ratio: float = 0.0,
) -> ModuleType:
    """Return a fake mediapipe module.

    Parameters
    ----------
    detect_face:
        Whether face_mesh.process() returns any landmarks.
    nose_positions:
        List of (x_norm, y_norm) for landmark[1] per frame.  If shorter than
        the number of frames, it cycles.
    mouth_open_ratio:
        The y-distance between landmarks 13 and 14 (normalised by frame height).
    """
    mp = ModuleType("mediapipe")
    solutions = SimpleNamespace()
    mp.solutions = solutions

    face_mesh_mod = SimpleNamespace()
    solutions.face_mesh = face_mesh_mod

    def make_landmark(x: float, y: float) -> SimpleNamespace:
        return SimpleNamespace(x=x, y=y)

    call_count = [0]

    def build_result(*args, **kwargs):
        idx = call_count[0]
        call_count[0] += 1

        if not detect_face:
            return SimpleNamespace(multi_face_landmarks=None)

        positions = nose_positions or [(0.5, 0.5)]
        nose_x, nose_y = positions[idx % len(positions)]

        # eye landmarks 33 and 263 are at x=0.3 and x=0.7 (eye_dist=0.4 * W)
        landmarks = {
            1: make_landmark(nose_x, nose_y),       # nose tip
            13: make_landmark(0.5, 0.5),             # upper lip
            14: make_landmark(0.5, 0.5 + mouth_open_ratio),  # lower lip
            33: make_landmark(0.3, 0.4),             # left eye outer
            263: make_landmark(0.7, 0.4),            # right eye outer
        }

        class FakeLandmarkList:
            def __getitem__(self, i):
                return landmarks.get(i, make_landmark(0.5, 0.5))

        face_lm = SimpleNamespace(landmark=FakeLandmarkList())
        return SimpleNamespace(multi_face_landmarks=[face_lm])

    face_mesh_instance = MagicMock()
    face_mesh_instance.process.side_effect = build_result
    face_mesh_instance.close = MagicMock()

    face_mesh_mod.FaceMesh = MagicMock(return_value=face_mesh_instance)
    return mp


# ---------------------------------------------------------------------------
# ReactionDetector tests
# ---------------------------------------------------------------------------

class TestReactionDetectorEdgeCases:
    def test_empty_window_returns_zero_scores(self):
        detector = ReactionDetector()
        window = FrameWindow(event_start_s=1.0, event_end_s=1.5, frames=[])
        result = detector.analyse(window)
        assert result.reaction_score == pytest.approx(0.0)
        assert result.motion_score == pytest.approx(0.0)
        assert result.head_shift_score == pytest.approx(0.0)

    def test_single_frame_returns_zero_scores(self):
        detector = ReactionDetector()
        window = _window([1.0])
        result = detector.analyse(window)
        assert result.reaction_score == pytest.approx(0.0)

    def test_result_preserves_event_timestamps(self):
        detector = ReactionDetector()
        cv2_mock = _make_cv2_mock(flow_magnitude=0.0)
        mp_mock = _make_mediapipe_mock(detect_face=False)
        with patch.dict(sys.modules, {"cv2": cv2_mock, "mediapipe": mp_mock}):
            result = detector.analyse(_window([1.0, 1.2, 1.4], event_start=2.0, event_end=3.0))
        assert result.event_start_s == pytest.approx(2.0)
        assert result.event_end_s == pytest.approx(3.0)


class TestMotionScore:
    def test_zero_motion_gives_zero_score(self):
        cv2_mock = _make_cv2_mock(flow_magnitude=0.0)
        mp_mock = _make_mediapipe_mock(detect_face=False)
        detector = ReactionDetector()
        with patch.dict(sys.modules, {"cv2": cv2_mock, "mediapipe": mp_mock}):
            result = detector.analyse(_window([1.05, 1.25, 1.45]))
        assert result.motion_score == pytest.approx(0.0)

    def test_full_motion_clamps_to_one(self):
        cv2_mock = _make_cv2_mock(flow_magnitude=_MOTION_SCALE * 10)
        mp_mock = _make_mediapipe_mock(detect_face=False)
        detector = ReactionDetector()
        with patch.dict(sys.modules, {"cv2": cv2_mock, "mediapipe": mp_mock}):
            result = detector.analyse(_window([1.05, 1.25, 1.45]))
        assert result.motion_score == pytest.approx(1.0)

    def test_moderate_motion_score_in_range(self):
        cv2_mock = _make_cv2_mock(flow_magnitude=_MOTION_SCALE * 0.5)
        mp_mock = _make_mediapipe_mock(detect_face=False)
        detector = ReactionDetector()
        with patch.dict(sys.modules, {"cv2": cv2_mock, "mediapipe": mp_mock}):
            result = detector.analyse(_window([1.05, 1.25, 1.45]))
        assert 0.0 < result.motion_score <= 1.0


class TestHeadShiftScore:
    def test_no_face_gives_zero_head_score(self):
        cv2_mock = _make_cv2_mock(flow_magnitude=0.0)
        mp_mock = _make_mediapipe_mock(detect_face=False)
        detector = ReactionDetector()
        with patch.dict(sys.modules, {"cv2": cv2_mock, "mediapipe": mp_mock}):
            result = detector.analyse(_window([1.05, 1.25, 1.45]))
        assert result.head_shift_score == pytest.approx(0.0)
        assert result.faces_detected == 0

    def test_stable_face_gives_low_head_score(self):
        cv2_mock = _make_cv2_mock(flow_magnitude=0.0)
        # Same nose position every frame → no shift
        mp_mock = _make_mediapipe_mock(detect_face=True, nose_positions=[(0.5, 0.5)])
        detector = ReactionDetector()
        with patch.dict(sys.modules, {"cv2": cv2_mock, "mediapipe": mp_mock}):
            result = detector.analyse(_window([1.05, 1.25, 1.45]))
        assert result.head_shift_score == pytest.approx(0.0)

    def test_large_head_turn_gives_high_score(self):
        cv2_mock = _make_cv2_mock(flow_magnitude=0.0)
        # Nose jumps from 0.2 to 0.8 → shift = 0.6 * 640 = 384 px (very large)
        mp_mock = _make_mediapipe_mock(detect_face=True, nose_positions=[(0.2, 0.5), (0.8, 0.5)])
        detector = ReactionDetector()
        with patch.dict(sys.modules, {"cv2": cv2_mock, "mediapipe": mp_mock}):
            result = detector.analyse(_window([1.05, 1.25, 1.45]))
        assert result.head_shift_score == pytest.approx(1.0)

    def test_faces_detected_count(self):
        cv2_mock = _make_cv2_mock(flow_magnitude=0.0)
        mp_mock = _make_mediapipe_mock(detect_face=True)
        detector = ReactionDetector()
        with patch.dict(sys.modules, {"cv2": cv2_mock, "mediapipe": mp_mock}):
            result = detector.analyse(_window([1.05, 1.25, 1.45]))
        assert result.faces_detected == 3


class TestMouthOpenScore:
    def test_closed_mouth_gives_zero_score(self):
        cv2_mock = _make_cv2_mock(flow_magnitude=0.0)
        mp_mock = _make_mediapipe_mock(detect_face=True, mouth_open_ratio=0.0)
        detector = ReactionDetector()
        with patch.dict(sys.modules, {"cv2": cv2_mock, "mediapipe": mp_mock}):
            result = detector.analyse(_window([1.05, 1.25, 1.45]))
        assert result.mouth_open_score == pytest.approx(0.0)

    def test_wide_open_mouth_clamps_to_one(self):
        cv2_mock = _make_cv2_mock(flow_magnitude=0.0)
        # mouth_open_ratio of 1.0 → height = frame_height; way above scale
        mp_mock = _make_mediapipe_mock(detect_face=True, mouth_open_ratio=1.0)
        detector = ReactionDetector()
        with patch.dict(sys.modules, {"cv2": cv2_mock, "mediapipe": mp_mock}):
            result = detector.analyse(_window([1.05, 1.25, 1.45]))
        assert result.mouth_open_score == pytest.approx(1.0)


class TestCombinedScore:
    def test_all_zero_signals_give_zero_reaction(self):
        cv2_mock = _make_cv2_mock(flow_magnitude=0.0)
        mp_mock = _make_mediapipe_mock(detect_face=False)
        detector = ReactionDetector()
        with patch.dict(sys.modules, {"cv2": cv2_mock, "mediapipe": mp_mock}):
            result = detector.analyse(_window([1.05, 1.25, 1.45]))
        assert result.reaction_score == pytest.approx(0.0)

    def test_combined_score_bounded_to_one(self):
        cv2_mock = _make_cv2_mock(flow_magnitude=_MOTION_SCALE * 100)
        mp_mock = _make_mediapipe_mock(
            detect_face=True,
            nose_positions=[(0.0, 0.5), (1.0, 0.5)],
            mouth_open_ratio=1.0,
        )
        detector = ReactionDetector()
        with patch.dict(sys.modules, {"cv2": cv2_mock, "mediapipe": mp_mock}):
            result = detector.analyse(_window([1.05, 1.25, 1.45]))
        assert result.reaction_score <= 1.0

    def test_weights_sum_to_one(self):
        assert _W_MOTION + _W_HEAD + _W_MOUTH == pytest.approx(1.0)

    def test_mediapipe_unavailable_falls_back_gracefully(self):
        """If mediapipe is not installed, reaction_score uses only motion."""
        cv2_mock = _make_cv2_mock(flow_magnitude=_MOTION_SCALE * 0.5)
        detector = ReactionDetector()
        # Remove mediapipe from sys.modules to simulate it being absent
        with patch.dict(sys.modules, {"cv2": cv2_mock, "mediapipe": None}):
            result = detector.analyse(_window([1.05, 1.25, 1.45]))
        # head and mouth scores should both be 0; motion contributes
        assert result.head_shift_score == pytest.approx(0.0)
        assert result.mouth_open_score == pytest.approx(0.0)
        assert result.reaction_score > 0.0
