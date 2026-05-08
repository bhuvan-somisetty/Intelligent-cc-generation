#!/usr/bin/env python3
"""CLI entry point for the Intelligent CC Suggestion Tool."""

import argparse
import logging
import sys
from pathlib import Path

from src.config import AudioConfig, Config, FusionConfig, VisualConfig
from src.pipeline import CCPipeline


def _build_config(args: argparse.Namespace) -> Config:
    return Config(
        audio=AudioConfig(confidence_threshold=args.audio_threshold),
        visual=VisualConfig(
            reaction_window_start=args.reaction_start,
            reaction_window_end=args.reaction_end,
        ),
        fusion=FusionConfig(decision_threshold=args.decision_threshold),
        max_suggestions=args.max_events,
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="intelligent-cc",
        description="Generate CC suggestions for non-speech audio events in a video.",
    )
    parser.add_argument("video", help="Path to the input video file")
    parser.add_argument(
        "-o", "--output-dir", default=None,
        help="Directory for output SRT/SLS files (default: same directory as video)"
    )
    parser.add_argument(
        "--audio-threshold", type=float, default=0.35,
        help="Minimum YAMNet confidence to consider an event (default: 0.35)"
    )
    parser.add_argument(
        "--decision-threshold", type=float, default=0.50,
        help="Minimum fusion score to emit a CC (default: 0.50)"
    )
    parser.add_argument(
        "--reaction-start", type=float, default=0.3,
        help="Reaction window start offset in seconds after event (default: 0.3)"
    )
    parser.add_argument(
        "--reaction-end", type=float, default=1.5,
        help="Reaction window end offset in seconds after event (default: 1.5)"
    )
    parser.add_argument(
        "--max-events", type=int, default=50,
        help="Maximum number of CC suggestions to emit (default: 50)"
    )
    parser.add_argument(
        "--evaluate", metavar="GROUND_TRUTH",
        help="Path to ground-truth JSON file; prints P/R/F1 after processing"
    )
    parser.add_argument("-v", "--verbose", action="store_true")

    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s  %(message)s",
        stream=sys.stderr,
    )

    config = _build_config(args)
    pipeline = CCPipeline(config)
    result = pipeline.run(args.video, output_dir=args.output_dir)

    print(f"\n{result.total_events_accepted}/{result.total_events_detected} events accepted")
    print(f"Processing time: {result.processing_time:.1f}s")

    stem = Path(result.video_path).stem
    out_dir = Path(args.output_dir) if args.output_dir else Path(result.video_path).parent
    print(f"SRT: {out_dir / f'{stem}_cc.srt'}")
    print(f"SLS: {out_dir / f'{stem}_cc.sls'}")

    if args.evaluate:
        from src.eval.evaluator import evaluate
        ev = evaluate(result.suggestions, args.evaluate)
        print(
            f"\nEvaluation  P={ev.precision:.3f}  R={ev.recall:.3f}  "
            f"F1={ev.f1:.3f}  overcaption={ev.overcaption_rate:.3f}"
        )
        print(f"  TP={ev.true_positives}  FP={ev.false_positives}  FN={ev.false_negatives}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
