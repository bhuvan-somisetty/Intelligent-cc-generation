"""cc_quality — accessibility standards validator for generated captions."""

from .models import Caption, ValidationReport, Violation
from .optimizer import optimize, write_srt
from .validator import parse_srt, validate, validate_file

__all__ = [
    "Caption",
    "ValidationReport",
    "Violation",
    "parse_srt",
    "validate",
    "validate_file",
    "optimize",
    "write_srt",
]
