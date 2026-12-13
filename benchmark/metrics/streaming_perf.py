from __future__ import annotations

import math
import os
import tracemalloc
from dataclasses import dataclass
from typing import Any

from benchmark.adapters.base import BaseTTSAdapter, SynthesisResult


@dataclass
class StreamingSampleMetrics:
    ttfa_cold_ms: float
    ttfa_warm_ms: float
    rtf: float
    underrun_rate: float
    peak_ram_mb: float
    audio_duration_s: float
    wall_time_s: float


def percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile (0-100) for a list of floats."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = int(math.floor(rank))
    high = min(len(ordered) - 1, low + 1)
    frac = rank - low
    return ordered[low] + frac * (ordered[high] - ordered[low])


def _has_psutil() -> bool:
    try:
        import psutil  # type: ignore  # noqa: F401

        return True
    except ImportError:
        return False


def _get_peak_ram_mb() -> float:
    """Return process RSS via psutil when available, else tracemalloc peak MB."""
    try:
        import psutil  # type: ignore

        proc = psutil.Process(os.getpid())
        return proc.memory_info().rss / (1024.0 * 1024.0)
    except ImportError:
        _, peak_bytes = tracemalloc.get_traced_memory()
        return peak_bytes / (1024.0 * 1024.0)


def _compute_underrun_rate(result: SynthesisResult) -> float:
    """Compute % of chunks arriving slower than the previous chunk's playback duration."""
    timestamps = result.chunk_timestamps_s
    durations = result.chunk_durations_s
    if len(timestamps) <= 1:
        return 0.0

    underruns = 0
    for idx in range(1, len(timestamps)):
        inter_chunk_s = max(0.0, timestamps[idx] - timestamps[idx - 1])
        prev_chunk_audio_s = durations[idx - 1]
        if prev_chunk_audio_s > 0.0 and inter_chunk_s > prev_chunk_audio_s:
            underruns += 1

    return (underruns / float(len(timestamps) - 1)) * 100.0


def measure_streaming_run(
    adapter: BaseTTSAdapter,
    text: str,
    ref_audio_path: str | None = None,
    lang: str = "vi",
    speaker_id: str | None = None,
    cached_voice_state: Any | None = None,
) -> tuple[SynthesisResult, StreamingSampleMetrics, Any]:
    """Run cold + warm streaming passes to record TTFA, RTF, Underrun%, and Peak RAM."""
    use_tracemalloc = not _has_psutil()
    was_tracing = tracemalloc.is_tracing()
    if use_tracemalloc and not was_tracing:
        tracemalloc.start()

    # Cold pass (includes voice reference encoding if applicable)
    cold_res = adapter.synthesize(
        text=text,
        ref_audio_path=ref_audio_path,
        voice_state=None,
        lang=lang,
        speaker_id=speaker_id,
    )
    ttfa_cold_ms = (
        (cold_res.chunk_timestamps_s[0] - cold_res.start_time_s) * 1000.0
        if cold_res.chunk_timestamps_s
        else cold_res.wall_time_s * 1000.0
    )

    # Warm pass (uses cached voice_state)
    voice_state = cached_voice_state
    if voice_state is None:
        voice_state = adapter.prepare_voice_state(ref_audio_path)

    warm_res = adapter.synthesize(
        text=text,
        ref_audio_path=ref_audio_path,
        voice_state=voice_state,
        lang=lang,
        speaker_id=speaker_id,
    )
    ttfa_warm_ms = (
        (warm_res.chunk_timestamps_s[0] - warm_res.start_time_s) * 1000.0
        if warm_res.chunk_timestamps_s
        else warm_res.wall_time_s * 1000.0
    )

    peak_ram_mb = _get_peak_ram_mb()
    if use_tracemalloc and not was_tracing:
        tracemalloc.stop()

    audio_dur = warm_res.duration_s
    rtf = (warm_res.wall_time_s / audio_dur) if audio_dur > 0.0 else float("inf")
    underrun_rate = _compute_underrun_rate(warm_res)

    metrics = StreamingSampleMetrics(
        ttfa_cold_ms=ttfa_cold_ms,
        ttfa_warm_ms=ttfa_warm_ms,
        rtf=rtf,
        underrun_rate=underrun_rate,
        peak_ram_mb=peak_ram_mb,
        audio_duration_s=audio_dur,
        wall_time_s=warm_res.wall_time_s,
    )
    return warm_res, metrics, voice_state
