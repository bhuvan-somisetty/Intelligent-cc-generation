import logging
from typing import List, Optional

import numpy as np

from ..config import VisualConfig
from ..models import AudioEvent, ReactionSignal
from .frame_extractor import FrameExtractor

logger = logging.getLogger(__name__)


class ReactionAnalyzer:
    """Goal 2: detects visible speaker/scene reactions using MediaPipe + optical flow."""

    def __init__(self, config: VisualConfig):
        self.config = config
        self.extractor = FrameExtractor(config)
        self._face_mesh = None

    def _init_mediapipe(self) -> None:
        if self._face_mesh is not None:
            return
        import mediapipe as mp  # deferred — heavy import

        self._face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=4,
            refine_landmarks=False,
            min_detection_confidence=0.5,
        )

    def analyze(self, video_path: str, event: AudioEvent) -> ReactionSignal:
        frames = self.extractor.extract_reaction_frames(video_path, event)

        if len(frames) < 2:
            logger.debug("Too few frames for event at %.2fs — reaction scores set to 0", event.start)
            return ReactionSignal(
                event=event, motion_score=0.0, face_shift_score=0.0, frame_count=len(frames)
            )

        motion = self._optical_flow_score(frames)
        face_shift = self._face_shift_score(frames)

        return ReactionSignal(
            event=event,
            motion_score=min(motion, 1.0),
            face_shift_score=min(face_shift, 1.0),
            frame_count=len(frames),
        )

    def _optical_flow_score(self, frames: List[np.ndarray]) -> float:
        import cv2  # deferred

        scores: List[float] = []
        for i in range(len(frames) - 1):
            g1 = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
            g2 = cv2.cvtColor(frames[i + 1], cv2.COLOR_BGR2GRAY)
            flow = cv2.calcOpticalFlowFarneback(g1, g2, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
            scores.append(float(np.mean(mag)) / self.config.motion_scale)
        return float(np.mean(scores)) if scores else 0.0

    def _face_shift_score(self, frames: List[np.ndarray]) -> float:
        import cv2  # deferred

        try:
            self._init_mediapipe()
        except ImportError:
            return self._haar_face_shift(frames)

        positions: List[tuple] = []
        for frame in frames:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self._face_mesh.process(rgb)
            if results.multi_face_landmarks:
                nose = results.multi_face_landmarks[0].landmark[1]
                positions.append((nose.x, nose.y))

        if len(positions) < 2:
            return 0.0

        shifts = [
            float(np.hypot(positions[i][0] - positions[i - 1][0],
                           positions[i][1] - positions[i - 1][1]))
            for i in range(1, len(positions))
        ]
        # Scale: a 5% frame-width head shift → score ≈ 1.0
        return float(np.mean(shifts)) * 20.0

    def _haar_face_shift(self, frames: List[np.ndarray]) -> float:
        """OpenCV Haar cascade fallback when MediaPipe is unavailable."""
        import cv2  # deferred

        cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        centers: List[tuple] = []
        for frame in frames:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(gray, 1.1, 4, minSize=(30, 30))
            if len(faces) > 0:
                x, y, w, h = faces[0]
                cx = (x + w / 2) / frame.shape[1]
                cy = (y + h / 2) / frame.shape[0]
                centers.append((cx, cy))

        if len(centers) < 2:
            return 0.0

        shifts = [
            float(np.hypot(centers[i][0] - centers[i - 1][0],
                           centers[i][1] - centers[i - 1][1]))
            for i in range(1, len(centers))
        ]
        return float(np.mean(shifts)) * 20.0
