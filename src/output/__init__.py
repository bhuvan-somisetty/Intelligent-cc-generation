"""Output writers for the CC suggestion pipeline (SRT and SLS formats)."""

from src.output.sls_writer import write_sls
from src.output.srt_writer import write_srt

__all__ = ["write_srt", "write_sls"]
