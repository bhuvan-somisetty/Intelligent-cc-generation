import subprocess
import tempfile
from pathlib import Path


SUPPORTED_FORMATS = {".mp4", ".avi", ".mkv", ".mov", ".webm", ".flv", ".m4v", ".wmv"}


class AudioExtractor:
    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate

    def extract(self, video_path: str) -> str:
        path = Path(video_path)
        if not path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")
        if path.suffix.lower() not in SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported format '{path.suffix}'. Supported: {sorted(SUPPORTED_FORMATS)}"
            )

        tmp = tempfile.mktemp(suffix=".wav")
        cmd = [
            "ffmpeg", "-y", "-i", str(path),
            "-vn",
            "-acodec", "pcm_s16le",
            "-ar", str(self.sample_rate),
            "-ac", "1",
            tmp,
            "-loglevel", "error",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg audio extraction failed: {result.stderr.strip()}")
        return tmp
