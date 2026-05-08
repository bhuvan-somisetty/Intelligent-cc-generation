from pathlib import Path
from typing import List

from ..models import CaptionSuggestion


def _ts(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int(round((seconds % 1) * 1000))
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(suggestions: List[CaptionSuggestion], output_path: str) -> str:
    blocks: List[str] = []
    for i, s in enumerate(suggestions, 1):
        blocks.append(f"{i}\n{_ts(s.start)} --> {_ts(s.end)}\n{s.text}\n")
    Path(output_path).write_text("\n".join(blocks), encoding="utf-8")
    return output_path
