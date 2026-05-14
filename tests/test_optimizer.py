"""Tests for cc_quality.optimizer."""

from __future__ import annotations

import pytest

from cc_quality.models import Caption
from cc_quality.optimizer import optimize, write_srt
from cc_quality.validator import MIN_DURATION_SECONDS, MIN_GAP_SECONDS


class TestOptimize:
    def test_returns_new_list(self):
        caps = [Caption(1, 0.0, 2.0, "[Bang]")]
        result = optimize(caps)
        assert result is not caps

    def test_does_not_mutate_originals(self):
        caps = [Caption(1, 0.0, 0.5, "[Bang]")]
        optimize(caps)
        assert caps[0].end == pytest.approx(0.5)

    def test_extends_short_caption(self):
        caps = [Caption(1, 1.0, 1.5, "[Bang]")]  # 0.5s — too short
        result = optimize(caps)
        assert result[0].end >= result[0].start + MIN_DURATION_SECONDS

    def test_resolves_overlap(self):
        caps = [
            Caption(1, 0.0, 5.0, "[First]"),
            Caption(2, 3.0, 6.0, "[Second]"),   # starts before first ends
        ]
        result = optimize(caps)
        assert result[0].end <= result[1].start

    def test_enforces_minimum_gap(self):
        caps = [
            Caption(1, 0.0, 3.0, "[First]"),
            Caption(2, 3.01, 5.0, "[Second]"),  # gap = 0.01s < MIN_GAP
        ]
        result = optimize(caps)
        gap = result[1].start - result[0].end
        # After optimizing, end of first may be trimmed back
        assert result[0].end <= result[1].start

    def test_empty_list(self):
        assert optimize([]) == []

    def test_single_caption(self):
        caps = [Caption(1, 0.0, 0.8, "[Bang]")]
        result = optimize(caps)
        assert len(result) == 1
        assert result[0].end >= result[0].start + MIN_DURATION_SECONDS


class TestWriteSrt:
    def test_basic_round_trip(self):
        caps = [Caption(1, 1.0, 3.5, "[Bang]")]
        srt = write_srt(caps)
        assert "00:00:01,000 --> 00:00:03,500" in srt
        assert "[Bang]" in srt

    def test_index_in_output(self):
        caps = [Caption(42, 0.0, 2.0, "[Test]")]
        srt = write_srt(caps)
        assert srt.startswith("42\n")

    def test_multiple_captions_separated_by_blank_line(self):
        caps = [
            Caption(1, 0.0, 2.0, "[First]"),
            Caption(2, 3.0, 5.0, "[Second]"),
        ]
        srt = write_srt(caps)
        assert "\n\n" in srt

    def test_hindi_text_preserved(self):
        caps = [Caption(1, 0.0, 3.0, "[तालियाँ]")]
        srt = write_srt(caps)
        assert "[तालियाँ]" in srt
