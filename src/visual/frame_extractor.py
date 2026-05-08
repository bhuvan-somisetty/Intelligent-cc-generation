from typing import List

import numpy as np

from ..config import VisualConfig
from ..models import AudioEvent


class FrameExtractor:
    def __init__(self, config: VisualConfig):
        self.config = config

    def extract_reaction_frames(
        self, video_path: str, event: AudioEvent
    ) -> List[np.ndarray]:
        """Extract frames from the reaction window that follows an audio event."""
        import cv2  # deferred — not needed in all code paths

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        window_start = event.start + self.config.reaction_window_start
        window_end = event.start + self.config.reaction_window_end
        timestamps = np.linspace(window_start, window_end, self.config.frames_per_window)

        frames: List[np.ndarray] = []
        try:
            for t in timestamps:
                cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
                ret, frame = cap.read()
                if ret:
                    frames.append(frame)
        finally:
            cap.release()

        return frames
