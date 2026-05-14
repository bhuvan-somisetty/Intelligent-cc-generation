from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Caption:
    index: int
    start: float   # seconds
    end: float     # seconds
    text: str

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class Violation:
    caption_index: int
    start_time: float
    rule: str
    severity: str   # 'error' | 'warning'
    detail: str
    suggested_fix: str = ""


@dataclass
class ValidationReport:
    violations: list[Violation] = field(default_factory=list)
    caption_count: int = 0
    quality_score: float = 100.0

    def errors(self) -> list[Violation]:
        return [v for v in self.violations if v.severity == "error"]

    def warnings(self) -> list[Violation]:
        return [v for v in self.violations if v.severity == "warning"]

    def passed(self) -> bool:
        return len(self.errors()) == 0
