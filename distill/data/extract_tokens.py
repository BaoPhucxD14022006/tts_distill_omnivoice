from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


def _load_manifest(paths: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"Manifest not found: {p}")
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def _encode_dry_run_codes(item: dict[str, Any], num_codebooks: int = 8, codebook_size: int = 2048) -> np.ndarray:
    """Create deterministic pseudo-RVQ [K, T] int16 codes for local smoke testing."""
    text = item.get("text", "")
    spk = item.get("speaker_id") or "default"
    word_count = max(4, len(text.split()))
    # 12.5 Hz -> ~3 frames per word
    t_frames = min(150, max(16, word_count * 3))
    seed = int(hashlib.md5(f"{spk}:{item.get('id', '')}".encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    codes = rng.integers(0, codebook_size, size=(num_codebooks, t_frames), dtype=np.int16)
    return codes


def _encode_mimi_batch(
    audio_paths: list[Path],
    mimi_model: Any,
    feature_extractor: Any,
    device: str,
    num_codebooks: int = 8,
) -> list[np.ndarray]:
    import soundfile as sf
    import torch

    waves: list[np.ndarray] = []
    target_sr = 24000
    for ap in audio_paths:
        wav, sr = sf.read(str(ap), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        if sr != target_sr and len(wav) > 1:
            try:
                import torchaudio

                wav = torchaudio.functional.resample(
                    torch.from_numpy(wav).unsqueeze(0), orig_freq=sr, new_freq=target_sr
                ).squeeze(0).numpy().astype(np.float32)
            except ImportError:
                from math import gcd
                from scipy.signal import resample_poly

                g = gcd(int(sr), int(target_sr))
                wav = resample_poly(wav, int(target_sr) // g, int(sr) // g).astype(np.float32)
        waves.append(wav)

    inputs = feature_extractor(
        raw_audio=waves,
        sampling_rate=target_sr,
        return_tensors="pt",
        padding=True,
    )
    input_values = inputs["input_values"].to(device)
    padding_mask = inputs.get("padding_mask")

    with torch.no_grad():
        encode_kwargs: dict[str, Any] = {"num_quantizers": num_codebooks}
        if padding_mask is not None and "padding_mask" in inspect.signature(mimi_model.encode).parameters:
            encode_kwargs["padding_mask"] = padding_mask.to(device)
        encoded = mimi_model.encode(input_values, **encode_kwargs)
        # encoded.audio_codes: [B, K, T]
        audio_codes = encoded.audio_codes.cpu().numpy().astype(np.int16)

    out_list: list[np.ndarray] = []
    max_frames = audio_codes.shape[2]
    for i in range(len(waves)):
        # Exact Mimi hop size at 24 kHz / 12.5 Hz is 1920 samples per frame
        valid_frames = min(max_frames, max(1, math.ceil(len(waves[i]) / 1920.0)))
        out_list.append(audio_codes[i, :num_codebooks, :valid_frames])
    return out_list


def _encode_mimi_batch_safe(
    audio_paths: list[Path],
    mimi_model: Any,
    feature_extractor: Any,
    device: str,
    num_codebooks: int = 8,
) -> list[np.ndarray]:
    """Encode a batch with automatic half-split fallback if CUDA OOM occurs."""
    try:
        return _encode_mimi_batch(
            audio_paths=audio_paths,
            mimi_model=mimi_model,
            feature_extractor=feature_extractor,
            device=device,
            num_codebooks=num_codebooks,
        )
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower() and len(audio_paths) > 1:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            mid = len(audio_paths) // 2
            print(
                f"[Mimi] OOM on batch_size={len(audio_paths)}, splitting into {mid}+{len(audio_paths) - mid}...",
                flush=True,
            )
            left = _encode_mimi_batch_safe(
                audio_paths=audio_paths[:mid],
                mimi_model=mimi_model,
                feature_extractor=feature_extractor,
                device=device,
                num_codebooks=num_codebooks,
            )
            right = _encode_mimi_batch_safe(
                audio_paths=audio_paths[mid:],
                mimi_model=mimi_model,
                feature_extractor=feature_extractor,
                device=device,
                num_codebooks=num_codebooks,
            )
            return left + right
        raise


def _row_length_sort_key(item: tuple[int, dict[str, Any]]) -> float:
    _, row = item
    dur = row.get("duration_s")
    if isinstance(dur, (int, float)):
        return float(dur)
    audio_path = row.get("audio_path")
    if audio_path:
        p = Path(audio_path)
        if p.exists():
            return float(p.stat().st_size)
    return 0.0


def extract_tokens(
    manifests: list[Path],
    out_dir: Path,
    num_codebooks: int = 8,
    codebook_size: int = 2048,
    val_ratio: float = 0.05,
    batch_size: int = 8,
    device: str = "auto",
    dry_run: bool = False,
) -> Path:
    rows = _load_manifest(manifests)
    if not rows:
        raise ValueError(
            f"Input manifest(s) contain 0 records: {manifests}. Check previous generation step."
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    mimi_model = None
    feature_extractor = None
    resolved_device = "cpu"

    if not dry_run:
        import torch
        from transformers import AutoFeatureExtractor, MimiModel

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "Requested --device cuda, but CUDA is not available. Enable GPU (e.g., Kaggle T4) or pass --device cpu."
            )
        resolved_device = "cuda" if (device == "auto" and torch.cuda.is_available()) else (
            device if device != "auto" else "cpu"
        )
        device_label = (
            f"{resolved_device} ({torch.cuda.get_device_name(0)})"
            if resolved_device == "cuda"
            else resolved_device
        )
        print(
            f"[Mimi] Loading kyutai/mimi on {device_label} | total_clips={len(rows)} | batch_size={batch_size}",
            flush=True,
        )
        mimi_model = MimiModel.from_pretrained("kyutai/mimi").to(resolved_device).eval()
        feature_extractor = AutoFeatureExtractor.from_pretrained("kyutai/mimi")

    all_records: list[dict[str, Any]] = []
    if dry_run:
        for row in rows:
            utt_id = str(row["id"])
            codes = _encode_dry_run_codes(row, num_codebooks=num_codebooks, codebook_size=codebook_size)
            npz_path = shards_dir / f"{utt_id}.npz"
            np.savez_compressed(npz_path, codes=codes)
            all_records.append(
                {
                    "id": utt_id,
                    "lang": row.get("lang", "vi"),
                    "style": row.get("style", "neutral"),
                    "speaker_id": row.get("speaker_id", "default"),
                    "text": row["text"],
                    "codes_path": f"shards/{utt_id}.npz",
                    "num_frames": int(codes.shape[1]),
                    "source": row.get("source", "dry_run"),
                }
            )
    else:
        indexed_rows = sorted(enumerate(rows), key=_row_length_sort_key)
        ordered_records: list[dict[str, Any] | None] = [None] * len(rows)
        total = len(rows)
        done = 0
        next_log = min(500, total)
        t_start = time.monotonic()

        for start in range(0, total, batch_size):
            batch_items = indexed_rows[start : start + batch_size]
            audio_paths = [Path(r["audio_path"]) for _, r in batch_items]
            batch_codes = _encode_mimi_batch_safe(
                audio_paths=audio_paths,
                mimi_model=mimi_model,
                feature_extractor=feature_extractor,
                device=resolved_device,
                num_codebooks=num_codebooks,
            )
            for (orig_idx, row), codes in zip(batch_items, batch_codes):
                utt_id = str(row["id"])
                npz_path = shards_dir / f"{utt_id}.npz"
                np.savez_compressed(npz_path, codes=codes)
                ordered_records[orig_idx] = {
                    "id": utt_id,
                    "lang": row.get("lang", "vi"),
                    "style": row.get("style", "neutral"),
                    "speaker_id": row.get("speaker_id", "default"),
                    "text": row["text"],
                    "codes_path": f"shards/{utt_id}.npz",
                    "num_frames": int(codes.shape[1]),
                    "source": row.get("source", "real"),
                }
            done += len(batch_items)
            if done >= next_log or done == total:
                elapsed = time.monotonic() - t_start
                rate = done / max(elapsed, 1e-6)
                eta = (total - done) / max(rate, 1e-6)
                pct = 100.0 * done / total
                print(
                    f"[Mimi] encoded={done}/{total} ({pct:.1f}%) | {rate:.1f} clips/s | elapsed={elapsed:.1f}s | eta={eta:.1f}s",
                    flush=True,
                )
                while next_log <= done:
                    next_log += 500
        all_records = [r for r in ordered_records if r is not None]

    full_manifest = out_dir / "manifest.jsonl"
    train_manifest = out_dir / "train_shards.jsonl"
    val_manifest = out_dir / "val_shards.jsonl"

    # Speaker-grouped train/val split when >= 5 distinct speakers exist so val tests unseen speakers cleanly
    unique_speakers = list(dict.fromkeys(str(r.get("speaker_id", "default")) for r in all_records))
    val_indices: set[int] = set()
    if len(all_records) >= 10:
        if len(unique_speakers) >= 5:
            n_val_spks = max(1, int(round(len(unique_speakers) * val_ratio)))
            val_spks = set(unique_speakers[:n_val_spks])
            val_indices = {
                idx for idx, r in enumerate(all_records) if str(r.get("speaker_id", "default")) in val_spks
            }
        else:
            n_val = max(1, int(len(all_records) * val_ratio))
            val_indices = set(range(n_val))

    n_val = len(val_indices)
    with (
        full_manifest.open("w", encoding="utf-8") as fm,
        train_manifest.open("w", encoding="utf-8") as tm,
        val_manifest.open("w", encoding="utf-8") as vm,
    ):
        for idx, rec in enumerate(all_records):
            line = json.dumps(rec, ensure_ascii=False) + "\n"
            fm.write(line)
            if idx in val_indices:
                vm.write(line)
            else:
                tm.write(line)

    print(
        f"Extracted {len(all_records)} Mimi 12.5Hz token shards -> {full_manifest} "
        f"(train={len(all_records) - n_val}, val={n_val})",
        flush=True,
    )
    return full_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-extract Mimi 12.5Hz RVQ tokens into int16 .npz shards.")
    parser.add_argument("--manifest", nargs="+", type=Path, required=True, help="Input manifest JSONL file(s).")
    parser.add_argument("--out-dir", type=Path, default=Path("data/tokens"))
    parser.add_argument("--num-codebooks", type=int, default=8)
    parser.add_argument("--codebook-size", type=int, default=2048)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    extract_tokens(
        manifests=args.manifest,
        out_dir=args.out_dir,
        num_codebooks=args.num_codebooks,
        codebook_size=args.codebook_size,
        val_ratio=args.val_ratio,
        batch_size=args.batch_size,
        device=args.device,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
