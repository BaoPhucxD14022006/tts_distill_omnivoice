from __future__ import annotations

import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Iterator


@dataclass
class AudioChunk:
    """Single audio chunk yielded during streaming synthesis."""

    pcm: list[float]
    sample_rate: int
    timestamp_s: float

    @property
    def duration_s(self) -> float:
        if self.sample_rate <= 0:
            return 0.0
        return len(self.pcm) / float(self.sample_rate)


@dataclass
class SynthesisResult:
    """Complete synthesis output aggregated from streaming chunks."""

    pcm: list[float]
    sample_rate: int
    chunk_timestamps_s: list[float] = field(default_factory=list)
    chunk_durations_s: list[float] = field(default_factory=list)
    start_time_s: float = 0.0
    end_time_s: float = 0.0

    @property
    def duration_s(self) -> float:
        if self.sample_rate <= 0:
            return 0.0
        return len(self.pcm) / float(self.sample_rate)

    @property
    def wall_time_s(self) -> float:
        return max(0.0, self.end_time_s - self.start_time_s)


class BaseTTSAdapter(ABC):
    """Abstract base adapter for CPU streaming TTS benchmark models."""

    name: str = "base"
    params_m: float = 0.0
    supports_streaming: bool = True
    supports_vi: bool = True
    supports_en: bool = True
    sample_rate: int = 24000

    def configure_cpu_threads(self, num_threads: int) -> None:
        """Pin CPU thread environment variables before loading or running inference."""
        threads_str = str(max(1, int(num_threads)))
        os.environ["OMP_NUM_THREADS"] = threads_str
        os.environ["MKL_NUM_THREADS"] = threads_str
        os.environ["OPENBLAS_NUM_THREADS"] = threads_str
        os.environ["NUMEXPR_NUM_THREADS"] = threads_str

        try:
            import torch

            torch.set_num_threads(max(1, int(num_threads)))
        except ImportError:
            pass

    def prepare_voice_state(self, ref_audio_path: str | None) -> Any:
        """Pre-encode/cache speaker reference state to measure Warm TTFA."""
        return None

    @abstractmethod
    def synthesize_stream(
        self,
        text: str,
        ref_audio_path: str | None = None,
        voice_state: Any | None = None,
        lang: str = "vi",
        speaker_id: str | None = None,
    ) -> Iterator[AudioChunk]:
        """Yield AudioChunk objects incrementally during synthesis."""
        raise NotImplementedError

    def synthesize(
        self,
        text: str,
        ref_audio_path: str | None = None,
        voice_state: Any | None = None,
        lang: str = "vi",
        speaker_id: str | None = None,
    ) -> SynthesisResult:
        """Collect all streaming chunks into a single SynthesisResult."""
        start_s = time.perf_counter()
        pcm_all: list[float] = []
        timestamps: list[float] = []
        durations: list[float] = []
        sr = self.sample_rate

        for chunk in self.synthesize_stream(
            text=text,
            ref_audio_path=ref_audio_path,
            voice_state=voice_state,
            lang=lang,
            speaker_id=speaker_id,
        ):
            sr = chunk.sample_rate
            pcm_all.extend(chunk.pcm)
            timestamps.append(chunk.timestamp_s)
            durations.append(chunk.duration_s)

        end_s = time.perf_counter()
        return SynthesisResult(
            pcm=pcm_all,
            sample_rate=sr,
            chunk_timestamps_s=timestamps,
            chunk_durations_s=durations,
            start_time_s=start_s,
            end_time_s=end_s,
        )
