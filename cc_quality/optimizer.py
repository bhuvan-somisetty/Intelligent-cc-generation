"""
Auto-fix common accessibility violations in parsed caption lists.

Fixes applied (in order):
  1. Extend captions that are too short to meet MIN_DURATION.
  2. Trim captions that overlap the next one after the fix above.
  3. Enforce a minimum gap between consecutive captions.

The optimizer never changes caption *text* — it only adjusts timestamps.
"""

from __future__ import annotations

import copy

from .models import Caption
from .validator import MIN_DURATION_SECONDS, MIN_GAP_SECONDS


def optimize(captions: list[Caption]) -> list[Caption]:
    """
    Return a new list of Caption objects with timing violations corrected.

    The original list is not mutated.
    """
    if not captions:
        return []

    fixed = copy.deepcopy(captions)

    # Pass 1: extend captions that are too short
    for cap in fixed:
        if cap.duration < MIN_DURATION_SECONDS:
            cap.end = cap.start + MIN_DURATION_SECONDS

    # Pass 2: resolve overlaps and enforce minimum gap (iterate forward)
    for i in range(len(fixed) - 1):
        cap = fixed[i]
        nxt = fixed[i + 1]
        max_end = nxt.start - MIN_GAP_SECONDS
        if cap.end > max_end:
            cap.end = max_end
        # If clipping made this caption too short, leave it — a human should
        # review captions that can't satisfy both constraints simultaneously.

    return fixed


def write_srt(captions: list[Caption]) -> str:
    """Serialise a list of Caption objects back to SRT format."""
    blocks: list[str] = []
    for cap in captions:
        blocks.append(
            f"{cap.index}\n"
            f"{_fmt_ts(cap.start)} --> {_fmt_ts(cap.end)}\n"
            f"{cap.text}"
        )
    return "\n\n".join(blocks) + "\n"


def _fmt_ts(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = round((seconds - int(seconds)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
