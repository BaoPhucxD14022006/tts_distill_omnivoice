from __future__ import annotations

import hashlib
import math
import time
from typing import Any, Iterator

from benchmark.adapters.base import AudioChunk, BaseTTSAdapter


class MockStreamingTTSAdapter(BaseTTSAdapter):
    """Pure-Python deterministic TTS adapter for dry-run verification without weights."""

    def __init__(
        self,
        name: str = "mock_omni_student_65m",
        params_m: float = 65.0,
        supports_streaming: bool = True,
        supports_vi: bool = True,
        supports_en: bool = True,
        base_ttfa_cold_ms: float = 135.0,
        base_ttfa_warm_ms: float = 65.0,
        per_chunk_delay_ms: float = 14.0,
        sample_rate: int = 24000,
    ) -> None:
        self.name = name
        self.params_m = params_m
        self.supports_streaming = supports_streaming
        self.supports_vi = supports_vi
        self.supports_en = supports_en
        self.base_ttfa_cold_ms = base_ttfa_cold_ms
        self.base_ttfa_warm_ms = base_ttfa_warm_ms
        self.per_chunk_delay_ms = per_chunk_delay_ms
        self.sample_rate = sample_rate
        self._num_threads = 4
        self._cycle_cache: dict[tuple[float, int], list[float]] = {}

    def configure_cpu_threads(self, num_threads: int) -> None:
        super().configure_cpu_threads(num_threads)
        self._num_threads = max(1, int(num_threads))

    def prepare_voice_state(self, ref_audio_path: str | None) -> dict[str, Any]:
        # Simulate encoding 3-5s reference audio once for warm-start caching.
        time.sleep(0.012 / max(1.0, self._num_threads / 2.0))
        seed_src = ref_audio_path or "default_speaker"
        digest = hashlib.sha256(seed_src.encode("utf-8")).hexdigest()
        return {"voice_hash": digest[:12], "cached": True}

    def synthesize_stream(
        self,
        text: str,
        ref_audio_path: str | None = None,
        voice_state: Any | None = None,
        lang: str = "vi",
        speaker_id: str | None = None,
    ) -> Iterator[AudioChunk]:
        word_count = max(3, len(text.split()))
        # Approximate realistic duration (~0.32s per word, bounded for fast dry-run)
        total_audio_s = min(4.8, max(1.0, word_count * 0.24))
        chunk_s = 0.16 if self.supports_streaming else total_audio_s
        num_chunks = max(1, int(math.ceil(total_audio_s / chunk_s)))

        # Scale simulated latency inversely (softly) with CPU threads.
        thread_factor = max(0.45, 2.0 / max(1, self._num_threads))
        ttfa_ms = (
            self.base_ttfa_warm_ms if voice_state is not None else self.base_ttfa_cold_ms
        ) * thread_factor

        # Deterministic speaker fundamental frequency based on speaker_id + model
        spk_key = f"{self.name}:{speaker_id or ref_audio_path or 'default'}"
        spk_hash = int(hashlib.md5(spk_key.encode("utf-8")).hexdigest()[:8], 16)
        f0_hz = 110.0 + (spk_hash % 140)

        samples_per_chunk = int(self.sample_rate * chunk_s)
        sample_offset = 0

        # Cache 0.5-second harmonic cycle per speaker so chunk 0 yields at true simulated TTFA
        cycle_len = self.sample_rate // 2
        cache_key = (f0_hz, spk_hash % 7)
        cycle_buf = self._cycle_cache.get(cache_key)
        if cycle_buf is None:
            cycle_buf = []
            for j in range(cycle_len):
                t = j / float(self.sample_rate)
                syllable_env = 0.35 + 0.55 * abs(math.sin(2.0 * math.pi * 2.0 * t + (spk_hash % 7)))
                f0_inst = f0_hz * (1.0 + 0.08 * math.sin(2.0 * math.pi * 2.0 * t))
                val = syllable_env * (
                    0.55 * math.sin(2.0 * math.pi * f0_inst * t)
                    + 0.25 * math.sin(2.0 * math.pi * 2.0 * f0_inst * t)
                )
                cycle_buf.append(max(-0.98, min(0.98, val * 0.45)))
            self._cycle_cache[cache_key] = cycle_buf

        for idx in range(num_chunks):
            delay_s = (ttfa_ms / 1000.0) if idx == 0 else (self.per_chunk_delay_ms * thread_factor / 1000.0)
            time.sleep(delay_s)

            n_samples = samples_per_chunk
            if idx == num_chunks - 1:
                remaining = int(total_audio_s * self.sample_rate) - sample_offset
                n_samples = max(int(0.08 * self.sample_rate), remaining)

            start_pos = sample_offset % cycle_len
            if start_pos + n_samples <= cycle_len:
                pcm = cycle_buf[start_pos : start_pos + n_samples]
            else:
                repeats = (start_pos + n_samples) // cycle_len + 1
                pcm = (cycle_buf * repeats)[start_pos : start_pos + n_samples]

            sample_offset += n_samples
            yield AudioChunk(
                pcm=pcm,
                sample_rate=self.sample_rate,
                timestamp_s=time.perf_counter(),
            )
