import json

import pytest

from src.eval.evaluator import EvalResult, _iou, evaluate
from src.models import CaptionSuggestion


def _suggestion(start, end, label="Gunshot, gunfire"):
    return CaptionSuggestion(
        label=label, text="[gunshot]", start=start, end=end,
        audio_confidence=0.9, reaction_confidence=0.7,
        decision_score=0.85, reason="audio+visual", index=1,
    )


def _write_gt(tmp_path, events):
    f = tmp_path / "gt.json"
    f.write_text(json.dumps(events), encoding="utf-8")
    return str(f)


def test_iou_full_overlap():
    assert _iou(0, 1, 0, 1) == pytest.approx(1.0)


def test_iou_no_overlap():
    assert _iou(0, 1, 2, 3) == pytest.approx(0.0)


def test_iou_partial_overlap():
    # intersection=0.5, union=1.5
    assert _iou(0, 1, 0.5, 1.5) == pytest.approx(0.5 / 1.5)


def test_perfect_match(tmp_path):
    gt = [{"label": "gunshot", "start": 10.0, "end": 11.0}]
    gt_path = _write_gt(tmp_path, gt)
    result = evaluate([_suggestion(10.0, 11.0)], gt_path)
    assert result.precision == pytest.approx(1.0)
    assert result.recall == pytest.approx(1.0)
    assert result.f1 == pytest.approx(1.0)
    assert result.overcaption_rate == pytest.approx(0.0)


def test_false_positive(tmp_path):
    gt = [{"label": "gunshot", "start": 10.0, "end": 11.0}]
    gt_path = _write_gt(tmp_path, gt)
    suggestions = [_suggestion(10.0, 11.0), _suggestion(30.0, 31.0)]
    result = evaluate(suggestions, gt_path)
    assert result.true_positives == 1
    assert result.false_positives == 1
    assert result.precision == pytest.approx(0.5)
    assert result.overcaption_rate == pytest.approx(0.5)


def test_false_negative(tmp_path):
    gt = [
        {"label": "gunshot", "start": 10.0, "end": 11.0},
        {"label": "explosion", "start": 30.0, "end": 31.0},
    ]
    gt_path = _write_gt(tmp_path, gt)
    result = evaluate([_suggestion(10.0, 11.0)], gt_path)
    assert result.false_negatives == 1
    assert result.recall == pytest.approx(0.5)


def test_empty_suggestions(tmp_path):
    gt = [{"label": "gunshot", "start": 10.0, "end": 11.0}]
    gt_path = _write_gt(tmp_path, gt)
    result = evaluate([], gt_path)
    assert result.precision == pytest.approx(0.0)
    assert result.recall == pytest.approx(0.0)
    assert result.f1 == pytest.approx(0.0)


def test_empty_ground_truth(tmp_path):
    gt_path = _write_gt(tmp_path, [])
    result = evaluate([_suggestion(10.0, 11.0)], gt_path)
    assert result.false_positives == 1
    assert result.overcaption_rate == pytest.approx(1.0)
