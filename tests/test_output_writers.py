import json

import pytest

from src.models import CaptionSuggestion, PipelineResult
from src.output.srt_writer import _ts, write_srt
from src.output.sls_writer import write_sls


def _make_suggestion(idx=1, start=12.0, end=13.5, label="Gunshot, gunfire"):
    return CaptionSuggestion(
        label=label,
        text="[gunshot]",
        start=start,
        end=end,
        audio_confidence=0.92,
        reaction_confidence=0.75,
        decision_score=0.86,
        reason="audio+visual",
        index=idx,
    )


# --- timestamp formatter ---

def test_ts_zero():
    assert _ts(0.0) == "00:00:00,000"


def test_ts_one_hour():
    assert _ts(3600.0) == "01:00:00,000"


def test_ts_mixed():
    assert _ts(3661.5) == "01:01:01,500"


def test_ts_sub_second():
    assert _ts(0.123) == "00:00:00,123"


# --- SRT writer ---

def test_write_srt_creates_file(tmp_path):
    path = str(tmp_path / "out.srt")
    write_srt([_make_suggestion()], path)
    assert (tmp_path / "out.srt").exists()


def test_write_srt_empty_produces_empty_file(tmp_path):
    path = str(tmp_path / "empty.srt")
    write_srt([], path)
    assert (tmp_path / "empty.srt").read_text(encoding="utf-8") == ""


def test_write_srt_format(tmp_path):
    path = str(tmp_path / "out.srt")
    write_srt([_make_suggestion(start=12.0, end=13.5)], path)
    content = (tmp_path / "out.srt").read_text(encoding="utf-8")
    assert "1\n" in content
    assert "00:00:12,000 --> 00:00:13,500" in content
    assert "[gunshot]" in content


def test_write_srt_multiple_suggestions(tmp_path):
    path = str(tmp_path / "out.srt")
    subs = [_make_suggestion(idx=i, start=float(i), end=float(i + 1)) for i in range(3)]
    write_srt(subs, path)
    content = (tmp_path / "out.srt").read_text(encoding="utf-8")
    assert content.count("[gunshot]") == 3


# --- SLS writer ---

def test_write_sls_creates_valid_json(tmp_path):
    path = str(tmp_path / "out.sls")
    result = PipelineResult(
        video_path="/videos/clip.mp4",
        suggestions=[_make_suggestion()],
        total_events_detected=5,
        total_events_accepted=1,
        processing_time=3.14,
    )
    write_sls(result, path)
    data = json.loads((tmp_path / "out.sls").read_text(encoding="utf-8"))
    assert data["total_detected"] == 5
    assert data["total_accepted"] == 1
    assert len(data["captions"]) == 1
    cap = data["captions"][0]
    assert cap["label"] == "Gunshot, gunfire"
    assert cap["text"] == "[gunshot]"
    assert cap["start"] == pytest.approx(12.0)
    assert cap["reason"] == "audio+visual"


def test_write_sls_empty_suggestions(tmp_path):
    path = str(tmp_path / "empty.sls")
    result = PipelineResult(video_path="/v/clip.mp4", processing_time=1.0)
    write_sls(result, path)
    data = json.loads((tmp_path / "empty.sls").read_text(encoding="utf-8"))
    assert data["captions"] == []
