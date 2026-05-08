import logging
import time
from pathlib import Path
from typing import Optional

from .audio.detector import YAMNetDetector
from .audio.extractor import AudioExtractor
from .config import Config
from .fusion.engine import DecisionEngine
from .models import PipelineResult, ReactionSignal
from .output.sls_writer import write_sls
from .output.srt_writer import write_srt
from .visual.analyzer import ReactionAnalyzer

logger = logging.getLogger(__name__)


class CCPipeline:
    """Orchestrates audio detection → visual reaction analysis → CC decision → output."""

    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self._audio_extractor = AudioExtractor(self.config.audio.sample_rate)
        self._audio_detector = YAMNetDetector(self.config.audio)
        self._visual_analyzer = ReactionAnalyzer(self.config.visual)
        self._decision_engine = DecisionEngine(self.config.fusion)

    def run(self, video_path: str, output_dir: Optional[str] = None) -> PipelineResult:
        t0 = time.perf_counter()
        video_path = str(Path(video_path).resolve())
        stem = Path(video_path).stem
        out_dir = Path(output_dir) if output_dir else Path(video_path).parent

        logger.info("Step 1/3  extracting audio from %s", video_path)
        audio_path = self._audio_extractor.extract(video_path)

        try:
            logger.info("Step 2/3  detecting audio events")
            events = self._audio_detector.detect(audio_path)
            logger.info("  %d non-speech events detected", len(events))

            logger.info("Step 3a/3  analyzing visual reactions")
            signals: list[ReactionSignal] = []
            for ev in events:
                sig = self._visual_analyzer.analyze(video_path, ev)
                signals.append(sig)

            logger.info("Step 3b/3  running CC decision engine")
            suggestions = self._decision_engine.batch_decide(signals)

            if len(suggestions) > self.config.max_suggestions:
                suggestions.sort(key=lambda s: s.decision_score, reverse=True)
                suggestions = suggestions[: self.config.max_suggestions]
                suggestions.sort(key=lambda s: s.start)

            result = PipelineResult(
                video_path=video_path,
                suggestions=suggestions,
                total_events_detected=len(events),
                total_events_accepted=len(suggestions),
                processing_time=time.perf_counter() - t0,
            )

            srt_path = str(out_dir / f"{stem}_cc.srt")
            sls_path = str(out_dir / f"{stem}_cc.sls")
            write_srt(suggestions, srt_path)
            write_sls(result, sls_path)

            logger.info(
                "Done: %d/%d events accepted  →  %s", len(suggestions), len(events), srt_path
            )
            return result

        finally:
            Path(audio_path).unlink(missing_ok=True)
