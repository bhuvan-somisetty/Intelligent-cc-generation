"""Frame extraction utilities for the visual reaction module (Goal 2).

Heavy imports (cv2) are deferred to method bodies so the module is
importable without OpenCV installed — keeps tests fast.
"""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass
class FrameWindow:
    """A window of frames extracted around a single audio event."""

    event_start_s: float
    event_end_s: float
    # Each entry is (timestamp_s, BGR ndarray).
    frames: list[tuple[float, object]]


class FrameExtractor:
    """Extracts video frames in a reaction window around detected audio events.

    The reaction window starts 100 ms before the event onset (to capture
    anticipatory reactions) and extends 1 500 ms past the event end.  Frames
    are sampled at *fps* frames-per-second inside that window.

    Parameters
    ----------
    reaction_before_s:
        How many seconds before event onset to start the window (default 0.1 s).
    reaction_after_s:
        How many seconds after event end to extend the window (default 1.5 s).
    sample_fps:
        Frame sampling rate inside the window (default 5 fps → one frame per
        200 ms, which is enough to detect head-turns and startled gestures).
    """

    def __init__(
        self,
        reaction_before_s: float = 0.1,
        reaction_after_s: float = 1.5,
        sample_fps: float = 5.0,
    ) -> None:
        self.reaction_before_s = reaction_before_s
        self.reaction_after_s = reaction_after_s
        self.sample_fps = sample_fps

    def extract(self, video_path: str, event_start_s: float, event_end_s: float) -> FrameWindow:
        """Return frames from *video_path* in the reaction window for one event.

        Parameters
        ----------
        video_path:
            Path to any video format supported by OpenCV.
        event_start_s, event_end_s:
            Start and end timestamps (in seconds) of the audio event.

        Raises
        ------
        IOError
            If *video_path* cannot be opened.
        """
        import cv2  # deferred

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError(f"Cannot open video file: {video_path}")

        try:
            return self._extract_frames(cap, event_start_s, event_end_s)
        finally:
            cap.release()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _extract_frames(self, cap, event_start_s: float, event_end_s: float) -> FrameWindow:
        import numpy as np

        win_start = max(0.0, event_start_s - self.reaction_before_s)
        win_end = event_end_s + self.reaction_after_s
        step_s = 1.0 / self.sample_fps

        timestamps = []
        t = win_start
        while t <= win_end:
            timestamps.append(round(t, 4))
            t += step_s

        frames: list[tuple[float, object]] = []
        for ts in timestamps:
            cap.set(1, int(ts * self._video_fps(cap)))
            ret, frame = cap.read()
            if ret and frame is not None:
                frames.append((ts, frame))

        return FrameWindow(event_start_s=event_start_s, event_end_s=event_end_s, frames=frames)

    @staticmethod
    def _video_fps(cap) -> float:
        import cv2  # deferred

        fps = cap.get(cv2.CAP_PROP_FPS)
        return fps if fps and fps > 0 else 25.0
