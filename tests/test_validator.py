"""Tests for cc_quality.validator — covers all accessibility rules."""

from __future__ import annotations

import textwrap

import pytest

from cc_quality.models import Caption
from cc_quality.validator import (
    MAX_WPM_ADULT,
    MAX_WPM_CHILDREN,
    MIN_DURATION_SECONDS,
    MIN_GAP_SECONDS,
    _is_devanagari,
    _word_count,
    parse_srt,
    validate,
)


# ── parse_srt ─────────────────────────────────────────────────────────────────

class TestParseSrt:
    def test_parses_basic_srt(self):
        srt = textwrap.dedent("""\
            1
            00:00:01,000 --> 00:00:03,000
            [Bang]

            2
            00:00:05,000 --> 00:00:08,000
            [Applause]
        """)
        caps = parse_srt(srt)
        assert len(caps) == 2
        assert caps[0].index == 1
        assert caps[0].start == 1.0
        assert caps[0].end == 3.0
        assert caps[0].text == "[Bang]"

    def test_parses_multiline_text(self):
        srt = "1\n00:00:01,000 --> 00:00:04,000\nLine one\nLine two\n"
        caps = parse_srt(srt)
        assert "Line one" in caps[0].text
        assert "Line two" in caps[0].text

    def test_parses_dot_separator(self):
        srt = "1\n00:00:01.000 --> 00:00:03.500\n[Test]\n"
        caps = parse_srt(srt)
        assert caps[0].end == pytest.approx(3.5)

    def test_ignores_malformed_blocks(self):
        srt = "bad block\n\n1\n00:00:01,000 --> 00:00:03,000\n[OK]\n"
        caps = parse_srt(srt)
        assert len(caps) == 1

    def test_empty_input(self):
        assert parse_srt("") == []

    def test_parses_hindi_text(self):
        srt = "1\n00:00:02,000 --> 00:00:05,000\n[तालियाँ]\n"
        caps = parse_srt(srt)
        assert caps[0].text == "[तालियाँ]"


# ── Text helpers ──────────────────────────────────────────────────────────────

class TestTextHelpers:
    def test_word_count_plain(self):
        assert _word_count("hello world") == 2

    def test_word_count_strips_tags(self):
        assert _word_count("<i>hello</i> world") == 2

    def test_is_devanagari_true(self):
        assert _is_devanagari("तालियाँ") is True

    def test_is_devanagari_false(self):
        assert _is_devanagari("[Applause]") is False

    def test_is_devanagari_mixed(self):
        assert _is_devanagari("Sound: धमाका") is True


# ── MIN_DURATION rule ─────────────────────────────────────────────────────────

class TestMinDuration:
    def _cap(self, duration: float) -> list[Caption]:
        return [Caption(index=1, start=0.0, end=duration, text="[Bang]")]

    def test_passes_at_minimum(self):
        report = validate(self._cap(MIN_DURATION_SECONDS))
        assert report.passed()

    def test_fails_below_minimum(self):
        report = validate(self._cap(0.8))
        errors = [v for v in report.violations if v.rule == "MIN_DURATION"]
        assert len(errors) == 1
        assert errors[0].severity == "error"

    def test_error_contains_suggested_fix(self):
        report = validate(self._cap(0.5))
        err = next(v for v in report.violations if v.rule == "MIN_DURATION")
        assert err.suggested_fix != ""


# ── READING_SPEED rule ────────────────────────────────────────────────────────

class TestReadingSpeed:
    def _cap(self, text: str, duration: float) -> list[Caption]:
        return [Caption(index=1, start=0.0, end=duration, text=text)]

    def test_passes_within_adult_limit(self):
        # 3 words in 3 seconds = 60 WPM — well within 220
        report = validate(self._cap("one two three", 3.0))
        speed_errs = [v for v in report.violations if v.rule == "READING_SPEED"]
        assert speed_errs == []

    def test_fails_above_adult_limit(self):
        # 50 words in 5 seconds = 600 WPM
        text = " ".join(["word"] * 50)
        report = validate(self._cap(text, 5.0))
        errs = [v for v in report.violations if v.rule == "READING_SPEED"]
        assert len(errs) == 1

    def test_children_limit_is_stricter(self):
        # 14 words in 4 seconds = 210 WPM — above children limit (130) but under adult (220)
        text = " ".join(["word"] * 14)
        adult_report = validate(self._cap(text, 4.0), content_type="adult")
        child_report = validate(self._cap(text, 4.0), content_type="children")
        adult_errs = [v for v in adult_report.violations if v.rule == "READING_SPEED"]
        child_errs = [v for v in child_report.violations if v.rule == "READING_SPEED"]
        assert adult_errs == []
        assert len(child_errs) == 1


# ── LINE_LENGTH rule ──────────────────────────────────────────────────────────

class TestLineLength:
    def test_passes_short_latin(self):
        report = validate([Caption(1, 0.0, 3.0, "[Bang]")])
        length_warns = [v for v in report.violations if v.rule == "LINE_LENGTH"]
        assert length_warns == []

    def test_warns_long_latin(self):
        long_text = "A" * 50  # exceeds 42-char BBC limit
        report = validate([Caption(1, 0.0, 5.0, long_text)])
        warns = [v for v in report.violations if v.rule == "LINE_LENGTH"]
        assert len(warns) == 1
        assert warns[0].severity == "warning"

    def test_devanagari_uses_tighter_limit(self):
        # 30 Devanagari chars — exceeds 28-char limit
        text = "क" * 30
        report = validate([Caption(1, 0.0, 5.0, text)])
        warns = [v for v in report.violations if v.rule == "LINE_LENGTH"]
        assert len(warns) == 1


# ── OVERLAP / MIN_GAP rules ───────────────────────────────────────────────────

class TestGapRules:
    def _two_caps(self, end_a: float, start_b: float) -> list[Caption]:
        return [
            Caption(1, 0.0, end_a, "[First]"),
            Caption(2, start_b, start_b + 2.0, "[Second]"),
        ]

    def test_passes_clean_gap(self):
        report = validate(self._two_caps(3.0, 5.0))
        gap_issues = [v for v in report.violations if v.rule in ("OVERLAP", "MIN_GAP")]
        assert gap_issues == []

    def test_detects_overlap(self):
        report = validate(self._two_caps(5.0, 4.0))  # 1-second overlap
        errs = [v for v in report.violations if v.rule == "OVERLAP"]
        assert len(errs) == 1
        assert errs[0].severity == "error"

    def test_warns_gap_below_minimum(self):
        gap = MIN_GAP_SECONDS / 2
        report = validate(self._two_caps(3.0, 3.0 + gap))
        warns = [v for v in report.violations if v.rule == "MIN_GAP"]
        assert len(warns) == 1
        assert warns[0].severity == "warning"


# ── Quality score ─────────────────────────────────────────────────────────────

class TestQualityScore:
    def test_perfect_captions_score_100(self):
        caps = [Caption(1, 0.0, 3.0, "[Bang]")]
        report = validate(caps)
        assert report.quality_score == pytest.approx(100.0)

    def test_score_decreases_with_violations(self):
        short = [Caption(1, 0.0, 0.5, "[X]")]  # too short
        report = validate(short)
        assert report.quality_score < 100.0

    def test_score_bounded_at_zero(self):
        # Many violations should not produce a negative score
        caps = [Caption(i, float(i), float(i) + 0.1, "A" * 100) for i in range(10)]
        report = validate(caps)
        assert report.quality_score >= 0.0


# ── validate_file ─────────────────────────────────────────────────────────────

class TestValidateFile:
    def test_validates_good_fixture(self, tmp_path):
        from cc_quality.validator import validate_file

        srt = tmp_path / "good.srt"
        srt.write_text(
            "1\n00:00:02,000 --> 00:00:05,000\n[Bang]\n", encoding="utf-8"
        )
        report = validate_file(str(srt))
        assert report.caption_count == 1

    def test_validates_hindi_fixture(self, tmp_path):
        from cc_quality.validator import validate_file

        srt = tmp_path / "hindi.srt"
        srt.write_text(
            "1\n00:00:02,000 --> 00:00:05,000\n[तालियाँ]\n", encoding="utf-8"
        )
        report = validate_file(str(srt))
        assert report.caption_count == 1
