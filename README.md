# Intelligent CC Generation

Automated closed-caption suggestion tool for non-speech audio events in educational videos.

## cc_quality — Caption Output Validator

Once the pipeline generates an SRT/SLS file, `cc_quality` checks whether those captions
are actually **readable and accessible** for deaf and hard-of-hearing viewers, against
three established standards:

| Standard | What it governs |
|---|---|
| WCAG 2.1 SC 1.2.2 | Captions must exist and be synchronised |
| FCC 47 CFR § 79.1 | Reading rate limits (220 WPM adult, 130 WPM children's content) |
| BBC Subtitle Guidelines 2024 | Minimum on-screen duration (1.5 s), line length (42 chars Latin / 28 Devanagari), inter-caption gap |

### Rules

| Rule | Severity | Trigger |
|---|---|---|
| `MIN_DURATION` | error | Caption on-screen < 1.5 s |
| `READING_SPEED` | error | WPM exceeds FCC limit for content type |
| `LINE_LENGTH` | warning | Longest line exceeds BBC character limit |
| `OVERLAP` | error | Caption end time exceeds next caption's start |
| `MIN_GAP` | warning | Gap between captions < 83 ms (~2 frames at 24 fps) |

### Install

```bash
pip install -e .
```

### Validate a file

```bash
cc-quality output.srt
cc-quality output.srt --content-type children
cc-quality output.srt --report json
```

Sample output:

```
────────────────────────────────────────────────────────────
  CC Quality Report  ·  output.srt
────────────────────────────────────────────────────────────
  Quality score : 74.0 / 100
  Captions      : 4
  Errors        : 2
  Warnings      : 1
────────────────────────────────────────────────────────────

  ✗ [MIN_DURATION] Caption #1  @00:01.00
     Caption displays for 0.80s (minimum 1.5s per BBC guidelines)
     → Extend end time to 2.500

  ✗ [READING_SPEED] Caption #2  @00:03.00
     Reading speed 960 WPM exceeds FCC limit of 220 WPM
     → Extend display duration or shorten the caption text
```

### Auto-fix timing violations

```bash
cc-quality output.srt --fix
# writes output_fixed.srt with corrected timestamps
cc-quality output.srt --fix --output reviewed.srt
```

The optimizer only adjusts **timestamps** — it never changes caption text.

### Use as a library

```python
from cc_quality import parse_srt, validate, optimize, write_srt

captions = parse_srt(open("output.srt").read())
report = validate(captions, content_type="adult")

print(f"Quality score: {report.quality_score:.1f}/100")
for v in report.violations:
    print(f"[{v.severity.upper()}] {v.rule}: {v.detail}")

if not report.passed():
    fixed = optimize(captions)
    open("fixed.srt", "w").write(write_srt(fixed))
```

### Hindi / Devanagari support

The validator automatically detects Devanagari script and applies the tighter
28-character line limit. Hindi caption text is preserved as-is through
parse → validate → optimize → write cycles.

### Run tests

```bash
pytest
```

39 tests covering all rules, edge cases, and the SRT round-trip.
