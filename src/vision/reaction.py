"""Speaker Reaction Detection Module (Goal 2).

Analyses a FrameWindow produced by FrameExtractor and returns a reaction
confidence score in [0, 1] indicating how strongly the speakers / scene
reacted to the audio event.

Three signals are combined:
  1. **Optical-flow motion** — mean magnitude of dense optical flow between
     consecutive frames.  Sudden large motion after the event onset is a
     strong reaction cue.
  2. **Face-landmark shift** — displacement of the nose-tip landmark between
     consecutive frames, detected by MediaPipe Face Mesh.  Head turns and
     startled flinches show up here even when the body is off-screen.
  3. **Mouth-open ratio** — ratio of mouth height to inter-eye distance.  A
     surprised open-mouth expression spikes this metric.

Heavy imports (cv2, mediapipe) are deferred to method bodies so the module is
importable without any ML stack installed.
"""

from __future__ import annotations

import dataclasses
import math

from src.vision.extractor import FrameWindow

# Reaction window split: frames before this offset (seconds relative to event
# onset) form the "baseline"; frames after form the "reaction" window.
_BASELINE_END_S: float = 0.0   # frames before onset = baseline
_REACTION_START_S: float = 0.05  # reaction starts 50 ms after onset

# Weights for the three signal components (must sum to 1.0).
_W_MOTION: float = 0.45
_W_HEAD: float = 0.35
_W_MOUTH: float = 0.20

# Motion threshold: mean optical-flow magnitude above this is considered a
# reaction (normalised to [0, 1] by dividing by this scale factor).
_MOTION_SCALE: float = 4.0

# Head-shift threshold in pixels; normalised by frame width.
_HEAD_SHIFT_SCALE: float = 0.06

# Mouth-open ratio that represents a clearly open mouth.
_MOUTH_OPEN_SCALE: float = 0.35


@dataclasses.dataclass
class ReactionResult:
    """Reaction analysis result for one audio event."""

    event_start_s: float
    event_end_s: float
    reaction_score: float   # [0, 1]
    motion_score: float     # [0, 1]  optical-flow component
    head_shift_score: float  # [0, 1]  face-landmark component
    mouth_open_score: float  # [0, 1]  mouth-open component
    faces_detected: int      # number of frames where a face was found


class ReactionDetector:
    """Detects speaker / scene reactions in a FrameWindow.

    Usage::

        from src.vision.extractor import FrameExtractor
        from src.vision.reaction import ReactionDetector

        extractor = FrameExtractor()
        detector = ReactionDetector()

        window = extractor.extract("video.mp4", event_start_s=5.2, event_end_s=5.7)
        result = detector.analyse(window)
        print(result.reaction_score)
    """

    def analyse(self, window: FrameWindow) -> ReactionResult:
        """Return a ReactionResult for *window*.

        If *window* has fewer than 2 frames, all scores are 0.0.
        """
        if len(window.frames) < 2:
            return ReactionResult(
                event_start_s=window.event_start_s,
                event_end_s=window.event_end_s,
                reaction_score=0.0,
                motion_score=0.0,
                head_shift_score=0.0,
                mouth_open_score=0.0,
                faces_detected=0,
            )

        reaction_frames = [
            (ts, frame)
            for ts, frame in window.frames
            if ts >= window.event_start_s + _REACTION_START_S
        ]
        if len(reaction_frames) < 2:
            reaction_frames = window.frames  # fallback: use all frames

        motion = self._optical_flow_score(reaction_frames)
        head, mouth, faces = self._mediapipe_scores(reaction_frames)

        combined = (
            _W_MOTION * motion
            + _W_HEAD * head
            + _W_MOUTH * mouth
        )

        return ReactionResult(
            event_start_s=window.event_start_s,
            event_end_s=window.event_end_s,
            reaction_score=round(min(combined, 1.0), 4),
            motion_score=round(motion, 4),
            head_shift_score=round(head, 4),
            mouth_open_score=round(mouth, 4),
            faces_detected=faces,
        )

    # ------------------------------------------------------------------
    # Signal 1: optical-flow motion
    # ------------------------------------------------------------------

    def _optical_flow_score(self, frames: list[tuple[float, object]]) -> float:
        import cv2
        import numpy as np

        magnitudes: list[float] = []
        for (_, f1), (_, f2) in zip(frames, frames[1:]):
            g1 = cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY)
            g2 = cv2.cvtColor(f2, cv2.COLOR_BGR2GRAY)
            flow = cv2.calcOpticalFlowFarneback(
                g1, g2, None, 0.5, 3, 15, 3, 5, 1.2, 0
            )
            mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            magnitudes.append(float(np.mean(mag)))

        if not magnitudes:
            return 0.0
        peak = max(magnitudes)
        return min(peak / _MOTION_SCALE, 1.0)

    # ------------------------------------------------------------------
    # Signal 2 & 3: face landmarks
    # ------------------------------------------------------------------

    def _mediapipe_scores(
        self, frames: list[tuple[float, object]]
    ) -> tuple[float, float, int]:
        """Return (head_shift_score, mouth_open_score, faces_detected)."""
        try:
            import mediapipe as mp
            import numpy as np
        except ImportError:
            return 0.0, 0.0, 0

        mp_face = mp.solutions.face_mesh
        face_mesh = mp_face.FaceMesh(
            static_image_mode=True,
            max_num_faces=2,
            refine_landmarks=True,
            min_detection_confidence=0.5,
        )

        nose_tips: list[tuple[float, float]] = []
        mouth_ratios: list[float] = []
        faces_found = 0

        try:
            for _, frame in frames:
                import cv2
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = face_mesh.process(rgb)
                if not result.multi_face_landmarks:
                    continue
                lm = result.multi_face_landmarks[0].landmark
                h, w = frame.shape[:2]
                faces_found += 1

                # Nose tip = landmark 1
                nose_tips.append((lm[1].x * w, lm[1].y * h))

                # Mouth: upper-lip centre = 13, lower-lip centre = 14
                # Inter-eye: left-eye outer = 33, right-eye outer = 263
                mouth_h = abs(lm[13].y - lm[14].y) * h
                eye_dist = abs(lm[33].x - lm[263].x) * w
                if eye_dist > 0:
                    mouth_ratios.append(mouth_h / eye_dist)
        finally:
            face_mesh.close()

        head_score = 0.0
        if len(nose_tips) >= 2:
            shifts = [
                math.hypot(nose_tips[i][0] - nose_tips[i - 1][0],
                           nose_tips[i][1] - nose_tips[i - 1][1])
                for i in range(1, len(nose_tips))
            ]
            # Normalise by a typical frame width proxy (640 px)
            ref_width = 640.0
            head_score = min(max(shifts) / (ref_width * _HEAD_SHIFT_SCALE), 1.0)

        mouth_score = 0.0
        if mouth_ratios:
            mouth_score = min(max(mouth_ratios) / _MOUTH_OPEN_SCALE, 1.0)

        return head_score, mouth_score, faces_found
