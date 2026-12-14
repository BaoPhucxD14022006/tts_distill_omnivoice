from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from distill.data.prepare_open_data import (
    _FALLBACK_SPEAKER_FIELDS,
    _FALLBACK_TEXT_FIELDS,
    _extract_audio_array_and_sr,
    _passes_audio_quality,
    _pick_field,
    clean_tts_text,
)

HIGGS_SAMPLE_RATE = 24000
HIGGS_NUM_CODEBOOKS = 8
HIGGS_CODEBOOK_SIZE = 1024


def _resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Anti-aliased resampling using torchaudio (or scipy polyphase fallback) instead of linear np.interp."""
    arr = np.asarray(audio, dtype=np.float32)
    if orig_sr == target_sr or len(arr) < 2:
        return arr
    try:
        import torch
        import torchaudio

        wav_t = torch.from_numpy(arr).unsqueeze(0)
        resampled = torchaudio.functional.resample(wav_t, orig_freq=orig_sr, new_freq=target_sr)
        return resampled.squeeze(0).numpy().astype(np.float32)
    except ImportError:
        from math import gcd
        from scipy.signal import resample_poly

        g = gcd(int(orig_sr), int(target_sr))
        return resample_poly(arr, int(target_sr) // g, int(orig_sr) // g).astype(np.float32)


def _encode_higgs_single(
    arr: np.ndarray,
    tokenizer_model: Any,
    feature_extractor: Any,
    device: str,
) -> np.ndarray:
    import torch

    inputs = feature_extractor(
        raw_audio=arr,
        sampling_rate=HIGGS_SAMPLE_RATE,
        return_tensors="pt",
    )
    input_values = inputs["input_values"].to(device)
    with torch.inference_mode():
        codes = tokenizer_model.encode(input_values).audio_codes.squeeze(0)
    codes_np = codes.detach().cpu().numpy().astype(np.int16)
    if codes_np.ndim != 2 or codes_np.shape[0] != HIGGS_NUM_CODEBOOKS:
        raise ValueError(f"Unexpected Higgs audio_codes shape: {codes_np.shape}")
    return codes_np


def _stream_source_to_higgs(
    dataset_name: str,
    config_name: str | None,
    split: str,
    lang: str,
    text_field: str,
    speaker_field: str,
    max_hours: float,
    shards_dir: Path,
    tokenizer_model: Any,
    feature_extractor: Any,
    device: str,
    min_dur_s: float = 1.2,
    max_dur_s: float = 15.0,
    min_frames: int = 30,
    max_frames: int = 400,
) -> list[dict[str, Any]]:
    from datasets import Audio, load_dataset

    ds = load_dataset(dataset_name, config_name, split=split, streaming=True)
    ds = ds.cast_column("audio", Audio(sampling_rate=HIGGS_SAMPLE_RATE))

    print(
        f"[Higgs] Streaming {dataset_name} (config={config_name}, split={split}, target={max_hours:.2f}h)...",
        flush=True,
    )
    collected_s = 0.0
    max_s = max_hours * 3600.0
    rejected = 0
    error_logs = 0
    records: list[dict[str, Any]] = []
    ds_tag = dataset_name.split("/")[-1]
    t_start = time.monotonic()

    for idx, sample in enumerate(ds):
        if collected_s >= max_s:
            break
        audio_info = sample.get("audio")
        raw_text = _pick_field(sample, text_field, _FALLBACK_TEXT_FIELDS)
        text = clean_tts_text(raw_text) if raw_text else ""
        if audio_info is None or len(text) < 4:
            rejected += 1
            continue

        try:
            arr, sr = _extract_audio_array_and_sr(audio_info, HIGGS_SAMPLE_RATE)
            arr = _resample_audio(arr, sr, HIGGS_SAMPLE_RATE)
            ok, dur_s = _passes_audio_quality(
                arr, HIGGS_SAMPLE_RATE, min_dur_s=min_dur_s, max_dur_s=max_dur_s
            )
            if not ok:
                rejected += 1
                continue

            codes = _encode_higgs_single(arr, tokenizer_model, feature_extractor, device)
            n_frames = int(codes.shape[1])
            if n_frames < min_frames or n_frames > max_frames:
                rejected += 1
                continue

            spk_raw = _pick_field(sample, speaker_field, _FALLBACK_SPEAKER_FIELDS)
            spk_str = str(spk_raw) if spk_raw is not None else f"utt_{idx}"
            utt_id = f"{lang}_{ds_tag}_{idx:07d}"
            npz_path = shards_dir / f"{utt_id}.npz"
            np.savez_compressed(npz_path, codes=codes)
        except Exception as exc:
            rejected += 1
            if error_logs < 5:
                print(f"[Higgs][{dataset_name}] Skipping sample {idx}: {exc}", flush=True)
                error_logs += 1
            continue

        records.append(
            {
                "id": utt_id,
                "lang": lang,
                "speaker_id": f"{lang}_{ds_tag}_{spk_str}",
                "text": text,
                "codes_path": f"shards/{utt_id}.npz",
                "num_frames": n_frames,
                "duration_s": round(dur_s, 3),
                "source": dataset_name,
            }
        )
        collected_s += dur_s
        if len(records) % 250 == 0:
            elapsed = time.monotonic() - t_start
            print(
                f"[Higgs][{dataset_name}] saved={len(records)} ({collected_s / 3600.0:.2f}h / {max_hours:.2f}h), "
                f"filtered={rejected}, elapsed={elapsed:.1f}s",
                flush=True,
            )

    print(
        f"[Higgs][{dataset_name}] Done: {len(records)} clips ({collected_s / 3600.0:.2f}h, filtered={rejected})",
        flush=True,
    )
    return records


def _create_dry_run_records(out_dir: Path, shards_dir: Path) -> list[dict[str, Any]]:
    samples = [
        ("vi_smoke_0001", "vi", "spk_vi_1", "Xin chào quý khách, hôm nay thời tiết Hà Nội rất mát mẻ."),
        ("vi_smoke_0002", "vi", "spk_vi_1", "Dạ bên em đang có flash sale cho ShopeeFood giá 299k nhé."),
        ("vi_smoke_0003", "vi", "spk_vi_2", "Cảm ơn anh Minh đã đặt hàng, đơn sẽ giao trong hôm nay."),
        ("en_smoke_0001", "en", "spk_en_1", "Good morning! Your appointment is confirmed for tomorrow morning."),
        ("en_smoke_0002", "en", "spk_en_1", "Please hold on while we verify your latest order details."),
        ("en_smoke_0003", "en", "spk_en_2", "Our voice synthesis model supports both Vietnamese and English."),
        ("vi_smoke_0004", "vi", "spk_vi_2", "Anh vui lòng nhập mã GIAM50K để được miễn phí vận chuyển."),
        ("vi_smoke_0005", "vi", "spk_vi_1", "Hệ thống đã ghi nhận yêu cầu hỗ trợ của chị Lan rồi ạ."),
        ("en_smoke_0004", "en", "spk_en_2", "Thank you for contacting customer support today."),
        ("vi_smoke_0006", "vi", "spk_vi_2", "Chúc anh chị một ngày làm việc thật hiệu quả và nhiều niềm vui."),
    ]
    records: list[dict[str, Any]] = []
    for utt_id, lang, spk, text in samples:
        seed = int(hashlib.md5(utt_id.encode("utf-8")).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        t_frames = min(180, max(50, len(text.split()) * 6))
        codes = rng.integers(0, HIGGS_CODEBOOK_SIZE, size=(HIGGS_NUM_CODEBOOKS, t_frames), dtype=np.int16)
        npz_path = shards_dir / f"{utt_id}.npz"
        np.savez_compressed(npz_path, codes=codes)
        records.append(
            {
                "id": utt_id,
                "lang": lang,
                "speaker_id": spk,
                "text": clean_tts_text(text),
                "codes_path": f"shards/{utt_id}.npz",
                "num_frames": int(t_frames),
                "duration_s": round(t_frames / 25.0, 3),
                "source": "dry_run",
            }
        )
    print(f"[Higgs][dry-run] Generated {len(records)} dummy Higgs [8, T] shards -> {out_dir}", flush=True)
    return records


def _write_splits(records: list[dict[str, Any]], out_dir: Path, val_ratio: float = 0.05) -> Path:
    if not records:
        raise ValueError("No Higgs token records were extracted.")
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(records)).tolist()
    n_val = max(1, int(len(records) * val_ratio)) if len(records) >= 10 else 0
    val_indices = set(perm[:n_val])

    full_path = out_dir / "manifest.jsonl"
    train_path = out_dir / "train_shards.jsonl"
    val_path = out_dir / "val_shards.jsonl"

    n_train = 0
    with (
        full_path.open("w", encoding="utf-8") as fm,
        train_path.open("w", encoding="utf-8") as tm,
        val_path.open("w", encoding="utf-8") as vm,
    ):
        for idx, rec in enumerate(records):
            line = json.dumps(rec, ensure_ascii=False) + "\n"
            fm.write(line)
            if idx in val_indices:
                vm.write(line)
            else:
                tm.write(line)
                n_train += 1

    print(
        f"[Higgs] Saved {len(records)} shards -> {full_path} (train={n_train}, val={len(val_indices)})",
        flush=True,
    )
    return full_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stream VI+EN datasets directly into HiggsAudioV2 [8, T] int16 .npz shards for OmniVoice KD."
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data/higgs_tokens"))
    parser.add_argument("--vi-dataset", type=str, default="JayLL13/vivoice-relabeled")
    parser.add_argument("--vi-config", type=str, default=None)
    parser.add_argument("--vi-split", type=str, default="train")
    parser.add_argument("--vi-text-field", type=str, default="text")
    parser.add_argument("--vi-speaker-field", type=str, default="channel")
    parser.add_argument("--vi-hours", type=float, default=15.0)

    parser.add_argument("--phoaudiobook-dataset", type=str, default="thivux/phoaudiobook")
    parser.add_argument("--phoaudiobook-split", type=str, default="train")
    parser.add_argument("--phoaudiobook-text-field", type=str, default="text")
    parser.add_argument("--phoaudiobook-speaker-field", type=str, default="speaker")
    parser.add_argument("--phoaudiobook-hours", type=float, default=15.0)

    parser.add_argument("--en-dataset", type=str, default="mythicinfinity/libritts_r")
    parser.add_argument("--en-config", type=str, default="clean")
    parser.add_argument("--en-split", type=str, default="train.clean.100")
    parser.add_argument("--en-text-field", type=str, default="text_normalized")
    parser.add_argument("--en-speaker-field", type=str, default="speaker_id")
    parser.add_argument("--en-hours", type=float, default=15.0)

    parser.add_argument("--tokenizer-path", type=str, default="bosonai/higgs-audio-v2-tokenizer")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--min-frames", type=int, default=30)
    parser.add_argument("--max-frames", type=int, default=400)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = args.out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        records = _create_dry_run_records(args.out_dir, shards_dir)
        _write_splits(records, args.out_dir, val_ratio=args.val_ratio)
        return

    import torch
    from transformers import AutoFeatureExtractor, HiggsAudioV2TokenizerModel

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested --device cuda, but CUDA is not available. Enable GPU (e.g., Kaggle T4).")
    resolved_device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else (
        args.device if args.device != "auto" else "cpu"
    )
    print(f"[Higgs] Loading {args.tokenizer_path} on {resolved_device}...", flush=True)
    feature_extractor = AutoFeatureExtractor.from_pretrained(args.tokenizer_path)
    tokenizer_model = HiggsAudioV2TokenizerModel.from_pretrained(
        args.tokenizer_path, device_map=resolved_device
    ).eval()

    all_records: list[dict[str, Any]] = []
    if args.vi_hours > 0:
        all_records.extend(
            _stream_source_to_higgs(
                dataset_name=args.vi_dataset,
                config_name=args.vi_config,
                split=args.vi_split,
                lang="vi",
                text_field=args.vi_text_field,
                speaker_field=args.vi_speaker_field,
                max_hours=args.vi_hours,
                shards_dir=shards_dir,
                tokenizer_model=tokenizer_model,
                feature_extractor=feature_extractor,
                device=resolved_device,
                min_frames=args.min_frames,
                max_frames=args.max_frames,
            )
        )
    if args.phoaudiobook_hours > 0:
        all_records.extend(
            _stream_source_to_higgs(
                dataset_name=args.phoaudiobook_dataset,
                config_name=None,
                split=args.phoaudiobook_split,
                lang="vi",
                text_field=args.phoaudiobook_text_field,
                speaker_field=args.phoaudiobook_speaker_field,
                max_hours=args.phoaudiobook_hours,
                shards_dir=shards_dir,
                tokenizer_model=tokenizer_model,
                feature_extractor=feature_extractor,
                device=resolved_device,
                min_frames=args.min_frames,
                max_frames=args.max_frames,
            )
        )
    if args.en_hours > 0:
        all_records.extend(
            _stream_source_to_higgs(
                dataset_name=args.en_dataset,
                config_name=args.en_config,
                split=args.en_split,
                lang="en",
                text_field=args.en_text_field,
                speaker_field=args.en_speaker_field,
                max_hours=args.en_hours,
                shards_dir=shards_dir,
                tokenizer_model=tokenizer_model,
                feature_extractor=feature_extractor,
                device=resolved_device,
                min_frames=args.min_frames,
                max_frames=args.max_frames,
            )
        )

    _write_splits(all_records, args.out_dir, val_ratio=args.val_ratio)


if __name__ == "__main__":
    main()
    # Bypass datasets>=4 streaming teardown thread deadlocks (fsspec/pyarrow/torchcodec) after early break.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
