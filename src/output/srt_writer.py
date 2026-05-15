"""SRT subtitle writer for detected audio events.

Heavy imports (pathlib) are stdlib — no ML stack required.
"""

from __future__ import annotations

from pathlib import Path

from src.audio.detector import AudioEvent


def _ts(seconds: float) -> str:
    """Format *seconds* as SRT timestamp ``HH:MM:SS,mmm``."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int(round((seconds % 1) * 1000))
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(events: list[AudioEvent], output_path: str) -> str:
    """Write *events* to an SRT file at *output_path*.

    Each event becomes one numbered subtitle block::

        1
        00:00:01,000 --> 00:00:04,500
        [alarm]

    Parameters
    ----------
    events:
        Ordered list of detected audio events.
    output_path:
        Destination path for the ``.srt`` file.  Parent directory must exist.

    Returns
    -------
    str
        The resolved absolute path that was written.
    """
    blocks: list[str] = []
    for i, ev in enumerate(events, 1):
        blocks.append(f"{i}\n{_ts(ev.start_s)} --> {_ts(ev.end_s)}\n{ev.label}\n")
    path = Path(output_path)
    path.write_text("\n".join(blocks), encoding="utf-8")
    return str(path.resolve())
