from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class ModelConfig:
    """Architecture configuration for OmniMTPModel v2 (Temporal AR + Weighted Local MTP)."""

    name: str = "omni_mtp_55m"
    vocab_size: int = 2500
    num_codebooks: int = 8  # Mimi 12.5 Hz RVQ codebooks
    codebook_size: int = 2048
    # Audio special offsets appended to codebook vocabulary: PAD, BOS, EOS, REF_BOS
    audio_pad_id: int = 2048
    audio_bos_id: int = 2049
    audio_eos_id: int = 2050
    audio_ref_bos_id: int = 2051

    d_model: int = 512
    n_layers: int = 10
    n_heads: int = 8
    n_kv_heads: int = 2
    d_ff: int = 1408

    mtp_d_model: int = 384
    mtp_n_layers: int = 3
    mtp_n_heads: int = 6
    mtp_d_ff: int = 1024

    max_seq_len: int = 2048
    rope_theta: float = 10000.0
    dropout: float = 0.05
    # OmniVoice-style decayed weights across 8 codebooks (emphasize cb0..cb2 over noisy cb5..cb7)
    codebook_weights: tuple[float, ...] = (8.0, 8.0, 6.0, 6.0, 4.0, 4.0, 2.0, 2.0)

    def __post_init__(self) -> None:
        if isinstance(self.codebook_weights, list):
            self.codebook_weights = tuple(float(w) for w in self.codebook_weights)

    @property
    def audio_vocab_size(self) -> int:
        return max(self.audio_pad_id, self.audio_bos_id, self.audio_eos_id, self.audio_ref_bos_id) + 1

    @classmethod
    def omni_mtp_55m(cls) -> "ModelConfig":
        return cls()

    @classmethod
    def tiny_smoke(cls) -> "ModelConfig":
        return cls(
            name="tiny_smoke",
            vocab_size=512,
            num_codebooks=8,
            codebook_size=2048,
            d_model=128,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            d_ff=256,
            mtp_d_model=96,
            mtp_n_layers=1,
            mtp_n_heads=4,
            mtp_d_ff=192,
            max_seq_len=512,
            dropout=0.0,
        )

    @classmethod
    def from_preset(cls, preset: str) -> "ModelConfig":
        if preset == "omni_mtp_55m":
            return cls.omni_mtp_55m()
        if preset == "tiny_smoke":
            return cls.tiny_smoke()
        raise ValueError(f"Unknown preset '{preset}'. Choose 'omni_mtp_55m' or 'tiny_smoke'.")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["codebook_weights"] = list(self.codebook_weights)
        return d


@dataclass
class TrainConfig:
    """Training configuration optimized for Colab / Kaggle T4 (16GB VRAM)."""

    precision: str = "fp16"  # fp16 AMP for T4 Turing Tensor Cores; fp32 on CPU
    batch_size: int = 4
    grad_accum_steps: int = 16
    gradient_checkpointing: bool = True

    lr: float = 4e-4
    min_lr: float = 1e-5
    warmup_steps: int = 400
    weight_decay: float = 0.05
    max_grad_norm: float = 1.0

    cb0_loss_weight: float = 1.0
    mtp_loss_weight: float = 0.7
    label_smoothing: float = 0.02
    prompt_drop_prob: float = 0.15

    max_steps: int = 12000
    save_every_steps: int = 500
    keep_last_k: int = 3
    log_every_steps: int = 10
    num_workers: int = 2
    max_minutes: float | None = None
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
