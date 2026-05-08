"""Evaluation module: precision / recall / F1 and overcaption rate.

Ground truth JSON format:
    [{"label": "gunshot", "start": 12.0, "end": 13.5}, ...]
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List

from ..models import CaptionSuggestion


@dataclass
class EvalResult:
    precision: float
    recall: float
    f1: float
    overcaption_rate: float
    true_positives: int
    false_positives: int
    false_negatives: int


def _iou(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    inter = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    union = (a_end - a_start) + (b_end - b_start) - inter
    return inter / union if union > 0 else 0.0


def evaluate(
    suggestions: List[CaptionSuggestion],
    ground_truth_path: str,
    iou_threshold: float = 0.3,
) -> EvalResult:
    with open(ground_truth_path, encoding="utf-8") as f:
        gt = json.load(f)

    matched_gt = set()
    tp = 0
    fp = 0

    for suggestion in suggestions:
        hit = False
        for i, g in enumerate(gt):
            if i in matched_gt:
                continue
            if _iou(suggestion.start, suggestion.end, g["start"], g["end"]) >= iou_threshold:
                matched_gt.add(i)
                hit = True
                break
        if hit:
            tp += 1
        else:
            fp += 1

    fn = len(gt) - len(matched_gt)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    overcaption_rate = fp / len(suggestions) if suggestions else 0.0

    return EvalResult(
        precision=precision,
        recall=recall,
        f1=f1,
        overcaption_rate=overcaption_rate,
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
    )
