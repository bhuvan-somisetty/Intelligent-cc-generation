"""Evaluation module for the CC suggestion pipeline (Goal 5)."""

from src.eval.evaluator import EvalReport, GroundTruthEvent, DetectedEvent, evaluate

__all__ = ["evaluate", "EvalReport", "GroundTruthEvent", "DetectedEvent"]
