"""SLS (PlanetRead JSON) writer for detected audio events.

SLS is PlanetRead's internal metadata format used alongside SRT to carry
per-event confidence scores and category information needed by the
downstream CC review interface.
"""

from __future__ import annotations

import json
from pathlib import Path

from src.audio.detector import AudioEvent
from src.audio.labels import AMBIENT, HIGH_IMPACT


def _category(label: str) -> str:
    """Classify *label* as HIGH_IMPACT, AMBIENT, or GENERAL."""
    if label in HIGH_IMPACT:
        return "HIGH_IMPACT"
    if label in AMBIENT:
        return "AMBIENT"
    return "GENERAL"


def write_sls(events: list[AudioEvent], output_path: str, *, source_path: str = "") -> str:
    """Write *events* to a PlanetRead SLS JSON file at *output_path*.

    The SLS format carries richer metadata than SRT — confidence scores and
    event category — so the CC review interface can prioritise or filter
    suggestions before publishing.

    Parameters
    ----------
    events:
        Ordered list of detected audio events.
    output_path:
        Destination path for the ``.sls`` file.  Parent directory must exist.
    source_path:
        Optional path to the source video/audio that was analysed.  Stored in
        the ``source`` field for traceability.

    Returns
    -------
    str
        The resolved absolute path that was written.
    """
    payload: dict = {
        "version": "1.0",
        "source": source_path,
        "total_events": len(events),
        "events": [
            {
                "index": i,
                "label": ev.label,
                "start_ms": round(ev.start_s * 1000),
                "end_ms": round(ev.end_s * 1000),
                "confidence": round(ev.confidence, 4),
                "category": _category(ev.label),
            }
            for i, ev in enumerate(events, 1)
        ],
    }
    path = Path(output_path)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return str(path.resolve())
