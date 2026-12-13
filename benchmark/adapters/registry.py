from __future__ import annotations

from typing import Any, Callable, Iterator

from benchmark.adapters.base import AudioChunk, BaseTTSAdapter
from benchmark.adapters.mock_adapter import MockStreamingTTSAdapter


class _SkeletonRealAdapter(BaseTTSAdapter):
    """Base skeleton for real TTS backends requiring external checkpoints/packages."""

    install_hint: str = ""

    def __init__(
        self,
        name: str,
        params_m: float,
        supports_streaming: bool,
        supports_vi: bool,
        supports_en: bool,
        install_hint: str,
    ) -> None:
        self.name = name
        self.params_m = params_m
        self.supports_streaming = supports_streaming
        self.supports_vi = supports_vi
        self.supports_en = supports_en
        self.install_hint = install_hint

    def synthesize_stream(
        self,
        text: str,
        ref_audio_path: str | None = None,
        voice_state: Any | None = None,
        lang: str = "vi",
        speaker_id: str | None = None,
    ) -> Iterator[AudioChunk]:
        raise NotImplementedError(
            f"Adapter '{self.name}' is a hookup skeleton. Install/configure its runtime first: {self.install_hint}"
        )


MODEL_REGISTRY: dict[str, Callable[[], BaseTTSAdapter]] = {
    # Dry-run mock models (zero external weights)
    "mock_omni_student_65m": lambda: MockStreamingTTSAdapter(
        name="mock_omni_student_65m",
        params_m=65.0,
        supports_streaming=True,
        supports_vi=True,
        supports_en=True,
        base_ttfa_cold_ms=115.0,
        base_ttfa_warm_ms=52.0,
        per_chunk_delay_ms=12.0,
    ),
    "mock_omnivoice_600m": lambda: MockStreamingTTSAdapter(
        name="mock_omnivoice_600m",
        params_m=600.0,
        supports_streaming=False,
        supports_vi=True,
        supports_en=True,
        base_ttfa_cold_ms=680.0,
        base_ttfa_warm_ms=640.0,
        per_chunk_delay_ms=0.0,
    ),
    "mock_vieneu_v3nano_48m": lambda: MockStreamingTTSAdapter(
        name="mock_vieneu_v3nano_48m",
        params_m=48.0,
        supports_streaming=True,
        supports_vi=True,
        supports_en=True,
        base_ttfa_cold_ms=125.0,
        base_ttfa_warm_ms=68.0,
        per_chunk_delay_ms=15.0,
    ),
    # Real model skeletons for VI + EN & EN-only baselines
    "omnivoice": lambda: _SkeletonRealAdapter(
        name="omnivoice",
        params_m=600.0,
        supports_streaming=False,
        supports_vi=True,
        supports_en=True,
        install_hint="k2-fsa/OmniVoice (Qwen3-0.6B NAR Masked Diffusion)",
    ),
    "omni_student_distill": lambda: _SkeletonRealAdapter(
        name="omni_student_distill",
        params_m=65.0,
        supports_streaming=True,
        supports_vi=True,
        supports_en=True,
        install_hint="Exported ONNX/GGUF Omni-CALM-VIEN-65M or Omni-MTP-VIEN-55M student checkpoint",
    ),
    "vieneu_v3nano": lambda: _SkeletonRealAdapter(
        name="vieneu_v3nano",
        params_m=48.0,
        supports_streaming=True,
        supports_vi=True,
        supports_en=True,
        install_hint="pip install vieneu (Vieneu(mode='v3nano', precision='int8'))",
    ),
    "vieneu_v3turbo": lambda: _SkeletonRealAdapter(
        name="vieneu_v3turbo",
        params_m=150.0,
        supports_streaming=True,
        supports_vi=True,
        supports_en=True,
        install_hint="pip install vieneu (Vieneu(mode='v3turbo'))",
    ),
    "vtts": lambda: _SkeletonRealAdapter(
        name="vtts",
        params_m=74.8,
        supports_streaming=True,
        supports_vi=True,
        supports_en=True,
        install_hint="tronghieuit/v-tts (Valtec-TTS 74.8M)",
    ),
    "supertonic3": lambda: _SkeletonRealAdapter(
        name="supertonic3",
        params_m=99.0,
        supports_streaming=False,
        supports_vi=True,
        supports_en=True,
        install_hint="Supertonic 3 ONNX Runtime (lang='vi' / 'en')",
    ),
    "zipvoice_vn": lambda: _SkeletonRealAdapter(
        name="zipvoice_vn",
        params_m=123.0,
        supports_streaming=False,
        supports_vi=True,
        supports_en=True,
        install_hint="k2-fsa ZipVoice-Distill Vietnamese checkpoint (NFE=8)",
    ),
    "zerotts": lambda: _SkeletonRealAdapter(
        name="zerotts",
        params_m=202.0,
        supports_streaming=True,
        supports_vi=True,
        supports_en=True,
        install_hint="zeroweight-ai/ZeroTTS ONNX Runtime",
    ),
    "moss_tts_nano": lambda: _SkeletonRealAdapter(
        name="moss_tts_nano",
        params_m=100.0,
        supports_streaming=True,
        supports_vi=False,
        supports_en=True,
        install_hint="OpenMOSS MOSS-TTS-Nano (100M ONNX)",
    ),
    "pocket_tts": lambda: _SkeletonRealAdapter(
        name="pocket_tts",
        params_m=100.0,
        supports_streaming=True,
        supports_vi=False,
        supports_en=True,
        install_hint="pip install pocket-tts (Kyutai Pocket TTS 100M, EN-only in VI+EN eval)",
    ),
    "m5_tts": lambda: _SkeletonRealAdapter(
        name="m5_tts",
        params_m=50.0,
        supports_streaming=True,
        supports_vi=False,
        supports_en=True,
        install_hint="ASLP-lab/M5-TTS (50M AR + Local MTP)",
    ),
}


def list_available_models() -> list[str]:
    return sorted(MODEL_REGISTRY.keys())


def get_adapter(model_name: str) -> BaseTTSAdapter:
    if model_name not in MODEL_REGISTRY:
        available = ", ".join(list_available_models())
        raise ValueError(f"Unknown model '{model_name}'. Available: {available}")
    return MODEL_REGISTRY[model_name]()
