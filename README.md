# Intelligent CC Suggestion Tool

A Python pipeline that watches a video file and generates closed-caption annotations for non-speech audio events — things like a gunshot, fireworks, or a crowd cheering — without over-captioning routine ambient sounds. Designed for Hindi and regional-language accessibility workflows at PlanetRead.

## Architecture

```
Video file
  │
  ▼
Audio extraction (ffmpeg → 16 kHz mono WAV)
  │
  ▼
Sound event detection (YAMNet, 521 AudioSet classes)
  │  • filters speech labels
  │  • merges adjacent detections
  ▼
Timestamped audio events
  │
  ▼
Visual reaction analysis (OpenCV optical flow + MediaPipe FaceMesh)
  │  • extracts frames 300–1500 ms after each event
  │  • computes motion score + face-shift score
  ▼
CC decision engine (category-aware fusion)
  │  • high_impact / social / interactive / ambient weights
  │  • high-impact boost for alarm, explosion, gunshot, siren …
  ▼
SRT + SLS output
```

## Setup

```bash
# Python 3.10+, ffmpeg must be on PATH
pip install -r requirements.txt
pip install -r requirements-dev.txt   # for tests only
```

## Usage

```bash
# Basic — outputs <video>_cc.srt and <video>_cc.sls next to the input
python main.py clip.mp4

# Custom thresholds
python main.py clip.mp4 \
    --audio-threshold 0.30 \
    --decision-threshold 0.45 \
    --max-events 30 \
    --output-dir /tmp/output \
    --verbose

# With evaluation (requires a ground-truth JSON file)
python main.py clip.mp4 --evaluate eval/ground_truth/clip.json
```

### CLI flags

| Flag | Default | Description |
|------|---------|-------------|
| `--audio-threshold` | 0.35 | Minimum YAMNet confidence to keep an event |
| `--decision-threshold` | 0.50 | Minimum fusion score to emit a CC |
| `--reaction-start` | 0.3 | Reaction window start (s after event) |
| `--reaction-end` | 1.5 | Reaction window end (s after event) |
| `--max-events` | 50 | Cap on total CC suggestions |
| `--evaluate` | — | Ground-truth JSON for P/R/F1 report |

## Output formats

**SRT** — standard subtitle, compatible with all players and editing tools:

```
1
00:00:12,000 --> 00:00:13,500
[gunshot]
```

**SLS** — structured JSON with full metadata per suggestion:

```json
{
  "index": 1,
  "label": "Gunshot, gunfire",
  "text": "[gunshot]",
  "start": 12.0,
  "end": 13.5,
  "audio_confidence": 0.9243,
  "reaction_confidence": 0.7120,
  "decision_score": 0.9100,
  "reason": "audio+visual"
}
```

## CC decision logic

Each detected audio event is scored as:

```
score = audio_weight × audio_confidence
      + visual_weight × reaction_confidence
      + 0.12  (if high-impact label)
```

Category weights:

| Category | Audio weight | Visual weight | Examples |
|----------|-------------|---------------|---------|
| high_impact | 0.85 | 0.15 | Gunshot, explosion, alarm, siren, fireworks |
| social | 0.55 | 0.45 | Laughter, applause, cheering, crying |
| interactive | 0.45 | 0.55 | Doorbell, dog bark, phone |
| ambient | 0.30 | 0.70 | Music, rain, traffic |

Events scoring below 0.50 are suppressed. High-impact events with strong audio confidence are accepted even without a clear visual reaction.

## India-specific labels

The label mapper includes categories beyond the standard AudioSet labels:

| YAMNet class | CC text |
|---|---|
| Fireworks | `[firecrackers]` |
| Drum | `[drums]` |
| Tabla | `[tabla]` |
| Dhol | `[dhol]` |
| Bell | `[bell]` |

## Evaluation

Ground-truth format — a JSON array of events with `start` / `end` in seconds:

```json
[
  {"label": "gunshot", "start": 12.0, "end": 13.5},
  {"label": "laughter", "start": 45.2, "end": 47.0}
]
```

The evaluator uses IoU ≥ 0.3 to determine a true positive:

```
Evaluation  P=0.833  R=0.714  F1=0.769  overcaption=0.167
  TP=5  FP=1  FN=2
```

## Running tests

```bash
pytest tests/ -v
```

All tests mock external models (YAMNet, MediaPipe, ffmpeg) — no downloads or GPU needed.

## Project structure

```
src/
  models.py               dataclasses shared across the pipeline
  config.py               typed config with defaults
  pipeline.py             end-to-end orchestrator
  audio/
    extractor.py          ffmpeg wrapper
    detector.py           YAMNet sound event detection
    labels.py             category mapping + CC text (India-specific)
  visual/
    frame_extractor.py    OpenCV frame sampling
    analyzer.py           optical flow + MediaPipe face-shift
  fusion/
    engine.py             category-aware decision engine
  output/
    srt_writer.py         SRT file generation
    sls_writer.py         SLS (JSON) file generation
  eval/
    evaluator.py          precision / recall / F1 + overcaption rate
tests/
main.py                   CLI entry point
requirements.txt
```
