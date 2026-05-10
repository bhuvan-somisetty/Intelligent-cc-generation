"""Tests for src.audio.labels — no ML dependencies required."""

import pytest

from src.audio.labels import (
    AMBIENT,
    HIGH_IMPACT,
    SPEECH_LABELS,
    to_cc_label,
)


class TestSpeechLabels:
    def test_common_speech_suppressed(self):
        for label in ("Speech", "Male speech, man speaking", "Whispering", "Cough"):
            assert label in SPEECH_LABELS

    def test_non_speech_not_in_speech_labels(self):
        assert "Gunshot, gunfire" not in SPEECH_LABELS
        assert "Explosion" not in SPEECH_LABELS


class TestToCCLabel:
    def test_speech_returns_none(self):
        assert to_cc_label("Speech") is None
        assert to_cc_label("Baby laughter") is None

    def test_exact_known_mapping(self):
        assert to_cc_label("Gunshot, gunfire") == "[gunshot]"
        assert to_cc_label("Explosion") == "[explosion]"
        assert to_cc_label("Fire alarm") == "[alarm]"
        assert to_cc_label("Applause") == "[applause]"

    def test_india_specific_labels(self):
        assert to_cc_label("Fireworks") == "[firecrackers]"
        assert to_cc_label("Tabla") == "[tabla]"
        assert to_cc_label("Dhol") == "[dhol]"
        assert to_cc_label("Temple bells") == "[temple bells]"

    def test_case_insensitive_match(self):
        assert to_cc_label("gunshot, gunfire") == "[gunshot]"
        assert to_cc_label("EXPLOSION") == "[explosion]"

    def test_substring_match(self):
        # "Bark" should match "Dog bark"-style entries
        assert to_cc_label("Bark") == "[dog barking]"

    def test_unmapped_non_speech_gets_fallback(self):
        label = to_cc_label("Helicopter")
        assert label == "[helicopter]"

    def test_fallback_is_lowercased(self):
        label = to_cc_label("Chainsaw")
        assert label == label.lower()


class TestHighImpactAndAmbient:
    def test_gunshot_is_high_impact(self):
        assert "[gunshot]" in HIGH_IMPACT
        assert "[explosion]" in HIGH_IMPACT
        assert "[alarm]" in HIGH_IMPACT

    def test_music_is_ambient(self):
        assert "[music]" in AMBIENT
        assert "[rain]" in AMBIENT
        assert "[traffic]" in AMBIENT

    def test_no_overlap(self):
        assert HIGH_IMPACT.isdisjoint(AMBIENT)
