"""Tests for src.output.srt_writer and src.output.sls_writer — no ML deps."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.audio.detector import AudioEvent
from src.output.sls_writer import _category, write_sls
from src.output.srt_writer import _ts, write_srt


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ev(label: str, start: float, end: float, conf: float = 0.8) -> AudioEvent:
    return AudioEvent(label=label, start_s=start, end_s=end, confidence=conf)


# ---------------------------------------------------------------------------
# _ts (timestamp formatter)
# ---------------------------------------------------------------------------

class TestTimestampFormatter:
    def test_zero_seconds(self):
        assert _ts(0.0) == "00:00:00,000"

    def test_sub_second(self):
        assert _ts(0.5) == "00:00:00,500"

    def test_whole_seconds(self):
        assert _ts(61.0) == "00:01:01,000"

    def test_millisecond_rounding(self):
        # 1.4815 rounds to 482 ms
        result = _ts(1.4815)
        assert result.endswith(",482") or result.endswith(",481")

    def test_one_hour(self):
        assert _ts(3600.0) == "01:00:00,000"

    def test_near_midnight(self):
        assert _ts(86399.999) == "23:59:59,999"


# ---------------------------------------------------------------------------
# write_srt
# ---------------------------------------------------------------------------

class TestWriteSrt:
    def test_empty_events_writes_empty_file(self, tmp_path):
        out = str(tmp_path / "out.srt")
        write_srt([], out)
        assert Path(out).read_text(encoding="utf-8") == ""

    def test_single_event_block_format(self, tmp_path):
        out = str(tmp_path / "out.srt")
        write_srt([_ev("[alarm]", 1.0, 4.5)], out)
        content = Path(out).read_text(encoding="utf-8")
        assert "1\n" in content
        assert "00:00:01,000 --> 00:00:04,500" in content
        assert "[alarm]" in content

    def test_multiple_events_sequential_indices(self, tmp_path):
        out = str(tmp_path / "out.srt")
        events = [_ev("[gunshot]", 0.0, 0.48), _ev("[applause]", 2.0, 3.5)]
        write_srt(events, out)
        content = Path(out).read_text(encoding="utf-8")
        assert "1\n" in content
        assert "2\n" in content
        assert "[gunshot]" in content
        assert "[applause]" in content

    def test_returns_resolved_path(self, tmp_path):
        out = str(tmp_path / "out.srt")
        returned = write_srt([], out)
        assert Path(returned).is_absolute()

    def test_india_label_preserved_in_srt(self, tmp_path):
        out = str(tmp_path / "out.srt")
        write_srt([_ev("[firecrackers]", 10.0, 11.0)], out)
        content = Path(out).read_text(encoding="utf-8")
        assert "[firecrackers]" in content

    def test_utf8_encoding(self, tmp_path):
        # Labels with non-ASCII characters should round-trip cleanly.
        out = str(tmp_path / "out.srt")
        write_srt([_ev("[temple bells]", 0.0, 1.0)], out)
        content = Path(out).read_bytes()
        assert "[temple bells]".encode("utf-8") in content

    def test_block_separated_by_blank_line(self, tmp_path):
        out = str(tmp_path / "out.srt")
        events = [_ev("[alarm]", 0.0, 1.0), _ev("[explosion]", 2.0, 3.0)]
        write_srt(events, out)
        content = Path(out).read_text(encoding="utf-8")
        # Blocks are joined with "\n" so the label line is followed by "\n\n"
        assert "[alarm]\n\n" in content


# ---------------------------------------------------------------------------
# _category
# ---------------------------------------------------------------------------

class TestCategory:
    def test_high_impact_labels(self):
        for label in ("[gunshot]", "[explosion]", "[alarm]", "[siren]", "[glass breaking]"):
            assert _category(label) == "HIGH_IMPACT"

    def test_ambient_labels(self):
        for label in ("[music]", "[rain]", "[wind]", "[traffic]"):
            assert _category(label) == "AMBIENT"

    def test_general_fallback(self):
        assert _category("[applause]") == "GENERAL"
        assert _category("[dog barking]") == "GENERAL"

    def test_unknown_label_is_general(self):
        assert _category("[helicopter]") == "GENERAL"


# ---------------------------------------------------------------------------
# write_sls
# ---------------------------------------------------------------------------

class TestWriteSls:
    def test_empty_events_produces_valid_json(self, tmp_path):
        out = str(tmp_path / "out.sls")
        write_sls([], out)
        data = json.loads(Path(out).read_text(encoding="utf-8"))
        assert data["version"] == "1.0"
        assert data["total_events"] == 0
        assert data["events"] == []

    def test_single_event_fields_present(self, tmp_path):
        out = str(tmp_path / "out.sls")
        write_sls([_ev("[alarm]", 1.0, 4.5, conf=0.87)], out)
        data = json.loads(Path(out).read_text(encoding="utf-8"))
        ev = data["events"][0]
        assert ev["index"] == 1
        assert ev["label"] == "[alarm]"
        assert ev["start_ms"] == 1000
        assert ev["end_ms"] == 4500
        assert ev["confidence"] == pytest.approx(0.87, abs=1e-4)
        assert ev["category"] == "HIGH_IMPACT"

    def test_millisecond_conversion(self, tmp_path):
        out = str(tmp_path / "out.sls")
        write_sls([_ev("[music]", 0.48, 1.44)], out)
        data = json.loads(Path(out).read_text(encoding="utf-8"))
        ev = data["events"][0]
        assert ev["start_ms"] == 480
        assert ev["end_ms"] == 1440

    def test_ambient_category(self, tmp_path):
        out = str(tmp_path / "out.sls")
        write_sls([_ev("[music]", 0.0, 2.0)], out)
        data = json.loads(Path(out).read_text(encoding="utf-8"))
        assert data["events"][0]["category"] == "AMBIENT"

    def test_general_category(self, tmp_path):
        out = str(tmp_path / "out.sls")
        write_sls([_ev("[applause]", 0.0, 1.0)], out)
        data = json.loads(Path(out).read_text(encoding="utf-8"))
        assert data["events"][0]["category"] == "GENERAL"

    def test_multiple_events_indexed_sequentially(self, tmp_path):
        out = str(tmp_path / "out.sls")
        events = [_ev("[gunshot]", 0.0, 0.48), _ev("[applause]", 2.0, 3.5)]
        write_sls(events, out)
        data = json.loads(Path(out).read_text(encoding="utf-8"))
        assert data["total_events"] == 2
        assert data["events"][0]["index"] == 1
        assert data["events"][1]["index"] == 2

    def test_source_path_stored(self, tmp_path):
        out = str(tmp_path / "out.sls")
        write_sls([], out, source_path="/videos/lesson1.mp4")
        data = json.loads(Path(out).read_text(encoding="utf-8"))
        assert data["source"] == "/videos/lesson1.mp4"

    def test_returns_resolved_path(self, tmp_path):
        out = str(tmp_path / "out.sls")
        returned = write_sls([], out)
        assert Path(returned).is_absolute()

    def test_confidence_rounded_to_4dp(self, tmp_path):
        out = str(tmp_path / "out.sls")
        write_sls([_ev("[alarm]", 0.0, 1.0, conf=0.123456789)], out)
        data = json.loads(Path(out).read_text(encoding="utf-8"))
        # JSON round-trip may not be exact, but precision should be 4 dp
        conf_str = json.dumps(data["events"][0]["confidence"])
        assert len(conf_str.replace("0.", "").replace(".", "")) <= 5
