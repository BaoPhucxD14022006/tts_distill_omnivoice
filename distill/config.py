from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class ModelConfig:
    """Architecture configuration for OmniMTPModel (Temporal AR + Local MTP)."""

    name: str = "omni_mtp_55m"
    vocab_size: int = 6000
    num_codebooks: int = 8  # Mimi 12.5 Hz RVQ codebooks
    codebook_size: int = 2048
    # Audio special offsets appended to codebook vocabulary: PAD, BOS, EOS
    audio_pad_id: int = 2048
    audio_bos_id: int = 2049
    audio_eos_id: int = 2050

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
    dropout: float = 0.1

    @property
    def audio_vocab_size(self) -> int:
        return self.codebook_size + 3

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
        return asdict(self)


@dataclass
class TrainConfig:
    """Training configuration optimized for Colab / Kaggle T4 (16GB VRAM)."""

    precision: str = "fp16"  # fp16 AMP for T4 Turing Tensor Cores; fp32 on CPU
    batch_size: int = 4
    grad_accum_steps: int = 16
    gradient_checkpointing: bool = True

    lr: float = 3e-4
    min_lr: float = 3e-5
    warmup_steps: int = 500
    weight_decay: float = 0.05
    max_grad_norm: float = 1.0

    cb0_loss_weight: float = 1.0
    mtp_loss_weight: float = 0.7
    label_smoothing: float = 0.05
    prompt_drop_prob: float = 0.15

    max_steps: int = 20000
    save_every_steps: int = 500
    keep_last_k: int = 3
    log_every_steps: int = 10
    max_minutes: float | None = None
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
