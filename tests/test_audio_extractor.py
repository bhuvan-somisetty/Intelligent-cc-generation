import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.audio.extractor import AudioExtractor


@pytest.fixture
def extractor():
    return AudioExtractor(sample_rate=16000)


def test_raises_when_file_missing(extractor, tmp_path):
    with pytest.raises(FileNotFoundError):
        extractor.extract(str(tmp_path / "nonexistent.mp4"))


def test_raises_for_unsupported_format(extractor, tmp_path):
    f = tmp_path / "clip.xyz"
    f.write_bytes(b"dummy")
    with pytest.raises(ValueError, match="Unsupported format"):
        extractor.extract(str(f))


def test_raises_on_ffmpeg_failure(extractor, tmp_path):
    f = tmp_path / "clip.mp4"
    f.write_bytes(b"dummy")
    mock_result = MagicMock()
    mock_result.returncode = 1
    mock_result.stderr = "invalid data"
    with patch("subprocess.run", return_value=mock_result):
        with pytest.raises(RuntimeError, match="ffmpeg audio extraction failed"):
            extractor.extract(str(f))


def test_returns_wav_path_on_success(extractor, tmp_path):
    f = tmp_path / "clip.mp4"
    f.write_bytes(b"dummy")
    mock_result = MagicMock()
    mock_result.returncode = 0

    with patch("subprocess.run", return_value=mock_result):
        with patch("tempfile.mktemp", return_value="/tmp/test_audio.wav"):
            result = extractor.extract(str(f))
    assert result.endswith(".wav")


def test_supports_all_declared_formats(extractor, tmp_path):
    from src.audio.extractor import SUPPORTED_FORMATS

    mock_result = MagicMock()
    mock_result.returncode = 0

    for ext in SUPPORTED_FORMATS:
        f = tmp_path / f"clip{ext}"
        f.write_bytes(b"dummy")
        with patch("subprocess.run", return_value=mock_result):
            with patch("tempfile.mktemp", return_value="/tmp/out.wav"):
                result = extractor.extract(str(f))
        assert result.endswith(".wav")
