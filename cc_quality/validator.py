"""
Accessibility standards validator for generated SRT/SLS caption files.

Checks output against:
  - WCAG 2.1 Success Criterion 1.2.2 (Captions)
  - FCC caption quality standards (47 CFR § 79.1)
  - BBC Subtitle Guidelines (2024)

Rules enforced:
  MIN_DURATION   — caption must be on-screen long enough to read
  READING_SPEED  — text must not scroll faster than viewers can follow
  LINE_LENGTH    — lines must not overflow a standard video frame
  OVERLAP        — captions must not collide in time
  MIN_GAP        — a brief pause between captions prevents visual blur
"""

from __future__ import annotations

import re

from .models import Caption, ValidationReport, Violation

# ── Standards constants ───────────────────────────────────────────────────────

# FCC § 79.1(j)(1): reading rate limits
MAX_WPM_CHILDREN = 130
MAX_WPM_ADULT = 220

# BBC Subtitle Guidelines 2024: minimum on-screen time
MIN_DURATION_SECONDS = 1.5

# BBC: maximum characters per line (42 for Latin, ~28 for Devanagari due to
# wider glyphs and conjuncts consuming more visual width)
MAX_LINE_CHARS_LATIN = 42
MAX_LINE_CHARS_DEVANAGARI = 28

# ~2 frames at 24 fps — avoids a "flash" gap that looks like a glitch
MIN_GAP_SECONDS = 0.083

# Penalty weights for quality score calculation
_PENALTY_ERROR = 10
_PENALTY_WARNING = 3


# ── SRT parsing ───────────────────────────────────────────────────────────────

def _parse_timestamp(ts: str) -> float:
    """Convert 'HH:MM:SS,mmm' or 'HH:MM:SS.mmm' to seconds."""
    ts = ts.strip().replace(",", ".")
    h, m, rest = ts.split(":")
    s, ms = rest.split(".")
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


def parse_srt(content: str) -> list[Caption]:
    """Parse SRT file text into a list of Caption objects."""
    captions: list[Caption] = []
    blocks = re.split(r"\n{2,}", content.strip())

    for block in blocks:
        lines = block.strip().splitlines()
        if len(lines) < 3:
            continue
        try:
            index = int(lines[0].strip())
            start_str, end_str = lines[1].split("-->")
            start = _parse_timestamp(start_str)
            end = _parse_timestamp(end_str)
            text = "\n".join(lines[2:]).strip()
            captions.append(Caption(index=index, start=start, end=end, text=text))
        except (ValueError, IndexError):
            continue

    return captions


# ── Text helpers ──────────────────────────────────────────────────────────────

_TAG_RE = re.compile(r"<[^>]+>|\{[^}]+\}")


def _strip_tags(text: str) -> str:
    return _TAG_RE.sub("", text)


def _word_count(text: str) -> int:
    return len(_strip_tags(text).split())


def _is_devanagari(text: str) -> bool:
    return bool(re.search(r"[ऀ-ॿ]", text))


def _max_line_chars(text: str) -> int:
    lines = _strip_tags(text).splitlines()
    return max((len(ln) for ln in lines), default=0)


# ── Validation rules ──────────────────────────────────────────────────────────

def _check_min_duration(cap: Caption) -> Violation | None:
    if cap.duration < MIN_DURATION_SECONDS:
        return Violation(
            caption_index=cap.index,
            start_time=cap.start,
            rule="MIN_DURATION",
            severity="error",
            detail=(
                f"Caption displays for {cap.duration:.2f}s "
                f"(minimum {MIN_DURATION_SECONDS}s per BBC guidelines)"
            ),
            suggested_fix=f"Extend end time to {cap.start + MIN_DURATION_SECONDS:.3f}",
        )
    return None


def _check_reading_speed(cap: Caption, max_wpm: int) -> Violation | None:
    words = _word_count(cap.text)
    if cap.duration <= 0 or words == 0:
        return None
    wpm = (words / cap.duration) * 60
    if wpm > max_wpm:
        return Violation(
            caption_index=cap.index,
            start_time=cap.start,
            rule="READING_SPEED",
            severity="error",
            detail=(
                f"Reading speed {wpm:.0f} WPM exceeds FCC limit of {max_wpm} WPM"
            ),
            suggested_fix="Extend display duration or shorten the caption text",
        )
    return None


def _check_line_length(cap: Caption) -> Violation | None:
    limit = MAX_LINE_CHARS_DEVANAGARI if _is_devanagari(cap.text) else MAX_LINE_CHARS_LATIN
    longest = _max_line_chars(cap.text)
    if longest > limit:
        return Violation(
            caption_index=cap.index,
            start_time=cap.start,
            rule="LINE_LENGTH",
            severity="warning",
            detail=(
                f"Longest line is {longest} chars; BBC guideline is ≤{limit} chars"
            ),
            suggested_fix="Break caption into two lines or shorten the text",
        )
    return None


def _check_overlap(cap: Caption, next_cap: Caption) -> Violation | None:
    gap = next_cap.start - cap.end
    if gap < 0:
        return Violation(
            caption_index=cap.index,
            start_time=cap.start,
            rule="OVERLAP",
            severity="error",
            detail=f"Caption overlaps the next by {-gap:.3f}s",
            suggested_fix=(
                f"Shorten end time to {next_cap.start - MIN_GAP_SECONDS:.3f}"
            ),
        )
    if gap < MIN_GAP_SECONDS:
        return Violation(
            caption_index=cap.index,
            start_time=cap.start,
            rule="MIN_GAP",
            severity="warning",
            detail=(
                f"Gap to next caption ({gap:.3f}s) is less than "
                f"{MIN_GAP_SECONDS:.3f}s — may look like a continuous caption"
            ),
            suggested_fix=(
                f"Reduce end time to {next_cap.start - MIN_GAP_SECONDS:.3f}"
            ),
        )
    return None


# ── Public API ────────────────────────────────────────────────────────────────

def validate(captions: list[Caption], content_type: str = "adult") -> ValidationReport:
    """
    Validate a list of captions against accessibility standards.

    Parameters
    ----------
    captions:      Parsed list of Caption objects.
    content_type:  'adult' (default) or 'children' — selects the FCC WPM limit.

    Returns
    -------
    ValidationReport with violations and quality_score (0–100).
    """
    max_wpm = MAX_WPM_CHILDREN if content_type == "children" else MAX_WPM_ADULT
    report = ValidationReport(caption_count=len(captions))

    for i, cap in enumerate(captions):
        for check in (
            _check_min_duration(cap),
            _check_reading_speed(cap, max_wpm),
            _check_line_length(cap),
        ):
            if check:
                report.violations.append(check)

        if i + 1 < len(captions):
            v = _check_overlap(cap, captions[i + 1])
            if v:
                report.violations.append(v)

    # Quality score: start at 100, subtract weighted penalties per caption
    if report.caption_count:
        raw_penalty = (
            len(report.errors()) * _PENALTY_ERROR
            + len(report.warnings()) * _PENALTY_WARNING
        ) / report.caption_count
        report.quality_score = max(0.0, 100.0 - raw_penalty * 10)

    return report


def validate_file(path: str, content_type: str = "adult") -> ValidationReport:
    """Convenience wrapper: read an SRT file from disk and validate it."""
    from pathlib import Path

    content = Path(path).read_text(encoding="utf-8")
    captions = parse_srt(content)
    return validate(captions, content_type=content_type)
