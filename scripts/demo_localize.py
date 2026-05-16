"""Demo: localize a set of CC events into any of the 9 supported languages.

Usage
-----
  python scripts/demo_localize.py
  python scripts/demo_localize.py --lang te
  python scripts/demo_localize.py --lang ta --level standard
  python scripts/demo_localize.py --list-languages

Supported language codes: en hi te ta kn bn mr gu pa
Literacy levels:          low  standard  expert
"""

import argparse
import io
import sys
import os

# Ensure Unicode output works on all platforms (Windows cp1252 would fail otherwise)
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.caption.localizer import (
    CaptionSignal,
    LiteracyLevel,
    SUPPORTED_LANGUAGES,
    batch_localize_with_report,
)

# A realistic set of CC events from an Indian educational video.
SAMPLE_EVENTS = [
    CaptionSignal("[temple bells]",  start_s=0.5,  end_s=2.1,  combined_score=0.91),
    CaptionSignal("[crowd noise]",   start_s=3.0,  end_s=5.5,  combined_score=0.78),
    CaptionSignal("[tabla]",         start_s=6.2,  end_s=9.0,  combined_score=0.95),
    CaptionSignal("[baby crying]",   start_s=10.1, end_s=11.8, combined_score=0.88),
    CaptionSignal("[firecrackers]",  start_s=12.5, end_s=14.0, combined_score=0.83),
    CaptionSignal("[rain]",          start_s=15.3, end_s=18.7, combined_score=0.72),
    CaptionSignal("[phone ringing]", start_s=20.0, end_s=21.2, combined_score=0.69),
    CaptionSignal("[dhol]",          start_s=22.5, end_s=25.0, combined_score=0.93),
    CaptionSignal("[applause]",      start_s=26.0, end_s=28.5, combined_score=0.85),
    CaptionSignal("[thunder]",       start_s=30.0, end_s=31.0, combined_score=0.77),
]

_LEVEL_MAP = {
    "low": LiteracyLevel.LOW_LITERACY,
    "standard": LiteracyLevel.STANDARD,
    "expert": LiteracyLevel.EXPERT,
}


def _fmt_time(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}"


def run(lang: str, level: LiteracyLevel) -> None:
    captions, report = batch_localize_with_report(SAMPLE_EVENTS, lang, level)

    lang_display = SUPPORTED_LANGUAGES.get(lang, "English")
    level_display = level.value.upper()
    print(f"\n=== Localized Captions | {lang_display} | {level_display} literacy ===\n")

    for cap in captions:
        dur = cap.end_s - cap.start_s
        print(
            f"  [{_fmt_time(cap.start_s)} --> {_fmt_time(cap.end_s)}]  "
            f"{cap.label_local:<32}  "
            f"aksharas={cap.akshara_count:2d}  "
            f"dur={dur:.2f}s  "
            f"RCI={cap.rci:5.1f}  "
            f"score={cap.combined_score:.2f}"
        )

    print(f"\n=== Accessibility Report ===")
    print(f"  Total captions       : {report.total_captions}")
    print(f"  Duration extended    : {report.extended_count} / {report.total_captions}")
    print(f"  Translation coverage : {report.coverage_pct:.1f}%")
    print(f"  Mean RCI             : {report.mean_rci:.1f} / 100")
    print(f"  Min RCI              : {report.min_rci:.1f} / 100")
    print(f"  Below RCI threshold  : {report.under_threshold_count} caption(s)")
    if report.under_threshold_count > 0:
        print(f"  [!] {report.under_threshold_count} caption(s) may be too fast for low-literacy viewers.")
    else:
        print(f"  [✓] All captions are accessible for low-literacy viewers.")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Demo: CC localization for Indian languages")
    parser.add_argument("--lang",  default="te", choices=list(SUPPORTED_LANGUAGES.keys()),
                        help="Target language BCP-47 code (default: te)")
    parser.add_argument("--level", default="low", choices=list(_LEVEL_MAP.keys()),
                        help="Viewer literacy level (default: low)")
    parser.add_argument("--list-languages", action="store_true",
                        help="Print all supported languages and exit")
    args = parser.parse_args()

    if args.list_languages:
        print("\nSupported languages:")
        for code, name in SUPPORTED_LANGUAGES.items():
            print(f"  {code:4s}  {name}")
        print()
        return

    run(args.lang, _LEVEL_MAP[args.level])


if __name__ == "__main__":
    main()
