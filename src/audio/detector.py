import csv
import io
import logging
import urllib.request
from typing import List, Optional

import numpy as np

from ..config import AudioConfig
from ..models import AudioEvent
from .labels import get_category

logger = logging.getLogger(__name__)

# YAMNet classes that represent speech — suppress these from CC suggestions.
_SPEECH_CLASSES = frozenset({
    "Speech", "Male speech, man speaking", "Female speech, woman speaking",
    "Child speech, kid speaking", "Conversation", "Narration, monologue",
    "Babbling", "Speech synthesizer", "Shout", "Bellow", "Whoop",
    "Yell", "Children shouting", "Screaming",
})

_YAMNET_HUB_URL = "https://tfhub.dev/google/yamnet/1"
_YAMNET_CLASS_MAP_URL = (
    "https://raw.githubusercontent.com/tensorflow/models/master"
    "/research/audioset/yamnet/yamnet_class_map.csv"
)


def _load_class_names() -> List[str]:
    with urllib.request.urlopen(_YAMNET_CLASS_MAP_URL, timeout=30) as resp:
        reader = csv.DictReader(io.TextIOWrapper(resp))
        return [row["display_name"] for row in reader]


class YAMNetDetector:
    """Goal 1: detects and classifies non-speech audio events via YAMNet."""

    def __init__(self, config: AudioConfig):
        self.config = config
        self._model = None
        self._class_names: Optional[List[str]] = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import tensorflow_hub as hub  # deferred — heavy import

        logger.info("Loading YAMNet from TensorFlow Hub")
        self._model = hub.load(_YAMNET_HUB_URL)
        self._class_names = _load_class_names()
        logger.info("YAMNet loaded (%d classes)", len(self._class_names))

    def detect(self, audio_path: str) -> List[AudioEvent]:
        import librosa

        self._ensure_loaded()

        waveform, _ = librosa.load(audio_path, sr=self.config.sample_rate, mono=True)
        scores, _, _ = self._model(waveform)
        scores = scores.numpy()  # (num_patches, 521)

        events: List[AudioEvent] = []
        for i, patch_scores in enumerate(scores):
            top_idx = int(np.argmax(patch_scores))
            label = self._class_names[top_idx]
            confidence = float(patch_scores[top_idx])

            if label in _SPEECH_CLASSES:
                continue
            if confidence < self.config.confidence_threshold:
                continue

            start = i * self.config.patch_duration
            end = start + self.config.patch_duration
            events.append(
                AudioEvent(
                    label=label,
                    confidence=confidence,
                    start=start,
                    end=end,
                    category=get_category(label),
                )
            )

        return self._merge_adjacent(events)

    def _merge_adjacent(self, events: List[AudioEvent]) -> List[AudioEvent]:
        """Merge consecutive detections of the same label within merge_gap seconds."""
        if not events:
            return events

        merged = [events[0]]
        for ev in events[1:]:
            prev = merged[-1]
            same_label = ev.label == prev.label
            close_enough = ev.start - prev.end <= self.config.merge_gap
            if same_label and close_enough:
                merged[-1] = AudioEvent(
                    label=prev.label,
                    confidence=max(prev.confidence, ev.confidence),
                    start=prev.start,
                    end=ev.end,
                    category=prev.category,
                )
            else:
                merged.append(ev)
        return merged
