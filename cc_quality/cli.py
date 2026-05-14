#!/usr/bin/env python3
"""
cc-quality — Accessibility standards checker for generated SRT caption files.

Usage
-----
  cc-quality input.srt
  cc-quality input.srt --content-type children
  cc-quality input.srt --fix --output fixed.srt
  cc-quality input.srt --report json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .optimizer import optimize, write_srt
from .validator import parse_srt, validate


def _print_text_report(report, filename: str) -> None:
    width = 60
    print(f"\n{'─' * width}")
    print(f"  CC Quality Report  ·  {filename}")
    print(f"{'─' * width}")
    print(f"  Quality score : {report.quality_score:.1f} / 100")
    print(f"  Captions      : {report.caption_count}")
    print(f"  Errors        : {len(report.errors())}")
    print(f"  Warnings      : {len(report.warnings())}")
    print(f"{'─' * width}")

    if not report.violations:
        print("  ✓  All captions meet accessibility standards.\n")
        return

    for v in report.violations:
        icon = "✗" if v.severity == "error" else "⚠"
        ts = f"{int(v.start_time // 60):02d}:{v.start_time % 60:05.2f}"
        print(f"\n  {icon} [{v.rule}] Caption #{v.caption_index}  @{ts}")
        print(f"     {v.detail}")
        if v.suggested_fix:
            print(f"     → {v.suggested_fix}")

    print()


def _print_json_report(report, filename: str) -> None:
    data = {
        "file": filename,
        "quality_score": round(report.quality_score, 2),
        "caption_count": report.caption_count,
        "errors": len(report.errors()),
        "warnings": len(report.warnings()),
        "violations": [
            {
                "caption": v.caption_index,
                "timestamp": round(v.start_time, 3),
                "rule": v.rule,
                "severity": v.severity,
                "detail": v.detail,
                "suggested_fix": v.suggested_fix,
            }
            for v in report.violations
        ],
    }
    print(json.dumps(data, ensure_ascii=False, indent=2))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cc-quality",
        description="Validate SRT caption files against WCAG 2.1 / FCC / BBC standards",
    )
    parser.add_argument("input", help="Path to SRT file")
    parser.add_argument(
        "--content-type",
        choices=["adult", "children"],
        default="adult",
        metavar="TYPE",
        help="Content type: 'adult' (220 WPM) or 'children' (130 WPM). Default: adult",
    )
    parser.add_argument(
        "--fix",
        action="store_true",
        help="Auto-fix timing violations and write a corrected SRT file",
    )
    parser.add_argument(
        "--output",
        metavar="FILE",
        help="Output path for fixed SRT (default: <input>_fixed.srt)",
    )
    parser.add_argument(
        "--report",
        choices=["text", "json"],
        default="text",
        help="Output format (default: text)",
    )

    args = parser.parse_args(argv)
    srt_path = Path(args.input)

    if not srt_path.exists():
        print(f"Error: file not found — {srt_path}", file=sys.stderr)
        return 2

    content = srt_path.read_text(encoding="utf-8")
    captions = parse_srt(content)

    if not captions:
        print("Error: no captions found in the file.", file=sys.stderr)
        return 2

    report = validate(captions, content_type=args.content_type)

    if args.report == "json":
        _print_json_report(report, srt_path.name)
    else:
        _print_text_report(report, srt_path.name)

    if args.fix:
        fixed = optimize(captions)
        out_path = Path(args.output) if args.output else srt_path.with_stem(srt_path.stem + "_fixed")
        out_path.write_text(write_srt(fixed), encoding="utf-8")
        print(f"Fixed captions written to: {out_path}")

    return 0 if report.passed() else 1


if __name__ == "__main__":
    sys.exit(main())
