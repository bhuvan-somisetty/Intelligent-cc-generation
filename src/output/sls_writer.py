import json
from pathlib import Path

from ..models import PipelineResult


def write_sls(result: PipelineResult, output_path: str) -> str:
    data = {
        "video": result.video_path,
        "total_detected": result.total_events_detected,
        "total_accepted": result.total_events_accepted,
        "processing_time_seconds": round(result.processing_time, 2),
        "captions": [
            {
                "index": s.index,
                "label": s.label,
                "text": s.text,
                "start": round(s.start, 3),
                "end": round(s.end, 3),
                "audio_confidence": round(s.audio_confidence, 4),
                "reaction_confidence": round(s.reaction_confidence, 4),
                "decision_score": round(s.decision_score, 4),
                "reason": s.reason,
            }
            for s in result.suggestions
        ],
    }
    Path(output_path).write_text(
        json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return output_path
