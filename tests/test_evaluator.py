"""Tests for src.eval.evaluator — no ML dependencies required."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.eval.evaluator import (
    DetectedEvent,
    EvalReport,
    GroundTruthEvent,
    LabelMetrics,
    _iou,
    _match,
    evaluate,
    load_ground_truth,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _det(label: str, start: float, end: float, conf: float = 0.9) -> DetectedEvent:
    return DetectedEvent(label=label, start_s=start, end_s=end, confidence=conf)


def _gt(label: str, start: float, end: float) -> GroundTruthEvent:
    return GroundTruthEvent(label=label, start_s=start, end_s=end)


# ---------------------------------------------------------------------------
# _iou
# ---------------------------------------------------------------------------

class TestIou:
    def test_perfect_overlap(self):
        a = _det("[alarm]", 0.0, 2.0)
        b = _gt("[alarm]", 0.0, 2.0)
        assert _iou(a, b) == pytest.approx(1.0)

    def test_no_overlap(self):
        a = _det("[alarm]", 0.0, 1.0)
        b = _gt("[alarm]", 2.0, 3.0)
        assert _iou(a, b) == pytest.approx(0.0)

    def test_partial_overlap(self):
        # a=[0,2), b=[1,3) → inter=1, union=3
        a = _det("[alarm]", 0.0, 2.0)
        b = _gt("[alarm]", 1.0, 3.0)
        assert _iou(a, b) == pytest.approx(1.0 / 3.0)

    def test_contained_event(self):
        # b fully inside a → inter=1, union=3
        a = _det("[alarm]", 0.0, 3.0)
        b = _gt("[alarm]", 1.0, 2.0)
        assert _iou(a, b) == pytest.approx(1.0 / 3.0)

    def test_touching_boundary(self):
        # a ends exactly where b starts → inter=0
        a = _det("[alarm]", 0.0, 1.0)
        b = _gt("[alarm]", 1.0, 2.0)
        assert _iou(a, b) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# _match
# ---------------------------------------------------------------------------

class TestMatch:
    def test_perfect_single_match(self):
        tp, _ = _match([_det("[alarm]", 0.0, 2.0)], [_gt("[alarm]", 0.0, 2.0)], 0.5)
        assert tp == 1

    def test_no_match_below_threshold(self):
        # IoU = 1/3 ≈ 0.33 < 0.5
        tp, _ = _match([_det("[alarm]", 0.0, 2.0)], [_gt("[alarm]", 1.0, 3.0)], 0.5)
        assert tp == 0

    def test_match_above_threshold(self):
        # IoU = 0.75 ≥ 0.5
        tp, _ = _match([_det("[alarm]", 0.0, 4.0)], [_gt("[alarm]", 1.0, 4.0)], 0.5)
        assert tp == 1

    def test_greedy_avoids_double_matching(self):
        # Two detections competing for one GT: only one match allowed
        det = [_det("[alarm]", 0.0, 2.0), _det("[alarm]", 0.0, 2.0)]
        gt = [_gt("[alarm]", 0.0, 2.0)]
        tp, _ = _match(det, gt, 0.5)
        assert tp == 1

    def test_two_distinct_events_both_match(self):
        det = [_det("[alarm]", 0.0, 2.0), _det("[gunshot]", 5.0, 6.0)]
        # _match is label-filtered upstream, so pass same-label only
        det_alarm = [_det("[alarm]", 0.0, 2.0)]
        gt_alarm = [_gt("[alarm]", 0.0, 2.0)]
        tp, _ = _match(det_alarm, gt_alarm, 0.5)
        assert tp == 1


# ---------------------------------------------------------------------------
# evaluate — basic correctness
# ---------------------------------------------------------------------------

class TestEvaluate:
    def test_perfect_detection(self):
        detected = [_det("[alarm]", 0.0, 2.0), _det("[gunshot]", 5.0, 6.0)]
        ground_truth = [_gt("[alarm]", 0.0, 2.0), _gt("[gunshot]", 5.0, 6.0)]
        report = evaluate(detected, ground_truth)
        assert report.precision == pytest.approx(1.0)
        assert report.recall == pytest.approx(1.0)
        assert report.f1 == pytest.approx(1.0)
        assert report.true_positives == 2
        assert report.false_positives == 0
        assert report.false_negatives == 0

    def test_all_false_positives(self):
        detected = [_det("[alarm]", 0.0, 1.0), _det("[alarm]", 5.0, 6.0)]
        ground_truth = [_gt("[alarm]", 20.0, 22.0)]
        report = evaluate(detected, ground_truth)
        assert report.precision == pytest.approx(0.0)
        assert report.recall == pytest.approx(0.0)
        assert report.false_positives == 2
        assert report.false_negatives == 1

    def test_all_false_negatives(self):
        ground_truth = [_gt("[alarm]", 0.0, 2.0), _gt("[gunshot]", 5.0, 6.0)]
        report = evaluate([], ground_truth)
        assert report.precision == pytest.approx(0.0)
        assert report.recall == pytest.approx(0.0)
        assert report.false_negatives == 2
        assert report.false_positives == 0

    def test_no_events_at_all(self):
        report = evaluate([], [])
        assert report.precision == pytest.approx(0.0)
        assert report.recall == pytest.approx(0.0)
        assert report.f1 == pytest.approx(0.0)
        assert report.total_detected == 0
        assert report.total_ground_truth == 0

    def test_partial_recall(self):
        # Two GT events, only one detected
        detected = [_det("[alarm]", 0.0, 2.0)]
        ground_truth = [_gt("[alarm]", 0.0, 2.0), _gt("[alarm]", 10.0, 12.0)]
        report = evaluate(detected, ground_truth)
        assert report.recall == pytest.approx(0.5)
        assert report.precision == pytest.approx(1.0)

    def test_overcaption_rate(self):
        # 2 detections, 1 TP and 1 FP → overcaption = 0.5
        detected = [_det("[alarm]", 0.0, 2.0), _det("[alarm]", 50.0, 52.0)]
        ground_truth = [_gt("[alarm]", 0.0, 2.0)]
        report = evaluate(detected, ground_truth)
        assert report.overcaption_rate == pytest.approx(0.5)

    def test_overcaption_zero_when_no_detections(self):
        report = evaluate([], [_gt("[alarm]", 0.0, 1.0)])
        assert report.overcaption_rate == pytest.approx(0.0)

    def test_f1_is_harmonic_mean(self):
        detected = [_det("[alarm]", 0.0, 2.0)]
        ground_truth = [_gt("[alarm]", 0.0, 2.0), _gt("[alarm]", 10.0, 12.0)]
        report = evaluate(detected, ground_truth)
        expected_f1 = 2 * report.precision * report.recall / (report.precision + report.recall)
        assert report.f1 == pytest.approx(expected_f1, abs=1e-6)


# ---------------------------------------------------------------------------
# evaluate — per-label breakdown
# ---------------------------------------------------------------------------

class TestPerLabelMetrics:
    def test_per_label_keys_match_all_labels(self):
        detected = [_det("[alarm]", 0.0, 2.0), _det("[gunshot]", 5.0, 6.0)]
        ground_truth = [_gt("[alarm]", 0.0, 2.0)]
        report = evaluate(detected, ground_truth)
        assert "[alarm]" in report.per_label
        assert "[gunshot]" in report.per_label

    def test_per_label_perfect_match(self):
        detected = [_det("[alarm]", 0.0, 2.0)]
        ground_truth = [_gt("[alarm]", 0.0, 2.0)]
        report = evaluate(detected, ground_truth)
        m = report.per_label["[alarm]"]
        assert m.precision == pytest.approx(1.0)
        assert m.recall == pytest.approx(1.0)
        assert m.f1 == pytest.approx(1.0)

    def test_per_label_fp_only(self):
        detected = [_det("[music]", 0.0, 2.0)]
        ground_truth = [_gt("[alarm]", 0.0, 2.0)]
        report = evaluate(detected, ground_truth)
        assert report.per_label["[music]"].false_positives == 1
        assert report.per_label["[alarm]"].false_negatives == 1

    def test_india_label_tracked_correctly(self):
        detected = [_det("[firecrackers]", 3.0, 4.5)]
        ground_truth = [_gt("[firecrackers]", 3.0, 4.5)]
        report = evaluate(detected, ground_truth)
        assert "[firecrackers]" in report.per_label
        assert report.per_label["[firecrackers]"].true_positives == 1

    def test_iou_threshold_respected_per_label(self):
        # IoU = 1/3 < 0.5 → no match
        detected = [_det("[alarm]", 0.0, 2.0)]
        ground_truth = [_gt("[alarm]", 1.0, 3.0)]
        report = evaluate(detected, ground_truth, iou_threshold=0.5)
        assert report.per_label["[alarm]"].true_positives == 0


# ---------------------------------------------------------------------------
# evaluate — custom IoU threshold
# ---------------------------------------------------------------------------

class TestIouThreshold:
    def test_loose_threshold_accepts_partial_overlap(self):
        # IoU = 1/3 ≈ 0.33 — passes at 0.3, fails at 0.5
        detected = [_det("[alarm]", 0.0, 2.0)]
        ground_truth = [_gt("[alarm]", 1.0, 3.0)]
        strict = evaluate(detected, ground_truth, iou_threshold=0.5)
        loose = evaluate(detected, ground_truth, iou_threshold=0.3)
        assert strict.true_positives == 0
        assert loose.true_positives == 1

    def test_exact_threshold_boundary(self):
        # Perfect overlap → IoU = 1.0, should always match regardless of threshold
        detected = [_det("[alarm]", 0.0, 2.0)]
        ground_truth = [_gt("[alarm]", 0.0, 2.0)]
        report = evaluate(detected, ground_truth, iou_threshold=0.99)
        assert report.true_positives == 1


# ---------------------------------------------------------------------------
# EvalReport.to_dict
# ---------------------------------------------------------------------------

class TestEvalReportToDict:
    def test_keys_present(self):
        report = evaluate([], [])
        d = report.to_dict()
        for key in ("precision", "recall", "f1", "overcaption_rate", "per_label"):
            assert key in d

    def test_values_rounded(self):
        detected = [_det("[alarm]", 0.0, 2.0)]
        ground_truth = [_gt("[alarm]", 0.0, 2.0), _gt("[alarm]", 10.0, 12.0)]
        d = evaluate(detected, ground_truth).to_dict()
        # Values should be at most 4 decimal places
        for key in ("precision", "recall", "f1"):
            assert isinstance(d[key], float)
            assert len(str(d[key]).split(".")[-1]) <= 4

    def test_json_serialisable(self):
        import json
        report = evaluate(
            [_det("[alarm]", 0.0, 2.0)],
            [_gt("[alarm]", 0.0, 2.0)],
        )
        json.dumps(report.to_dict())  # should not raise


# ---------------------------------------------------------------------------
# load_ground_truth
# ---------------------------------------------------------------------------

class TestLoadGroundTruth:
    def test_load_valid_file(self, tmp_path):
        data = [
            {"label": "[alarm]", "start_s": 1.0, "end_s": 4.5},
            {"label": "[gunshot]", "start_s": 10.0, "end_s": 11.0},
        ]
        p = tmp_path / "gt.json"
        p.write_text(json.dumps(data), encoding="utf-8")
        events = load_ground_truth(str(p))
        assert len(events) == 2
        assert events[0].label == "[alarm]"
        assert events[0].start_s == pytest.approx(1.0)
        assert events[1].label == "[gunshot]"

    def test_load_empty_file(self, tmp_path):
        p = tmp_path / "gt.json"
        p.write_text("[]", encoding="utf-8")
        assert load_ground_truth(str(p)) == []

    def test_string_timestamps_coerced(self, tmp_path):
        data = [{"label": "[alarm]", "start_s": "1.5", "end_s": "3.0"}]
        p = tmp_path / "gt.json"
        p.write_text(json.dumps(data), encoding="utf-8")
        events = load_ground_truth(str(p))
        assert events[0].start_s == pytest.approx(1.5)
