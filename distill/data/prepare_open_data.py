from __future__ import annotations

import argparse
import json
import math
import wave
from pathlib import Path
from typing import Any


def _write_wav_float(path: Path, samples: list[float], sample_rate: int = 24000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm16 = bytearray()
    for s in samples:
        clamped = max(-1.0, min(1.0, float(s)))
        val = int(round(clamped * 32767.0))
        pcm16.extend(int(val).to_bytes(2, byteorder="little", signed=True))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(pcm16))


def _create_dummy_dataset(out_dir: Path, sample_rate: int = 24000) -> Path:
    """Create a minimal local real-data manifest + WAVs for offline smoke tests."""
    audio_dir = out_dir / "audio_real"
    manifest_path = out_dir / "manifests" / "real_vi_en.jsonl"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    rows = [
        {
            "id": "real_vi_01",
            "lang": "vi",
            "speaker_id": "real_spk_vi_01",
            "text": "Xin chào quý khách, cảm ơn anh đã liên hệ tổng đài hỗ trợ khách hàng.",
            "duration_s": 2.4,
            "source": "dummy_real",
        },
        {
            "id": "real_vi_02",
            "lang": "vi",
            "speaker_id": "real_spk_vi_01",
            "text": "Đơn hàng của anh đang được giao bởi đối tác vận chuyển và sẽ tới trong hôm nay.",
            "duration_s": 2.6,
            "source": "dummy_real",
        },
        {
            "id": "real_en_01",
            "lang": "en",
            "speaker_id": "real_spk_en_01",
            "text": "Welcome to our automated assistant. How can I help you with your order today?",
            "duration_s": 2.5,
            "source": "dummy_real",
        },
        {
            "id": "real_en_02",
            "lang": "en",
            "speaker_id": "real_spk_en_01",
            "text": "Your payment has been confirmed and your tracking code is ready in the app.",
            "duration_s": 2.4,
            "source": "dummy_real",
        },
    ]

    with manifest_path.open("w", encoding="utf-8") as mf:
        for idx, row in enumerate(rows):
            wav_path = audio_dir / f"{row['id']}.wav"
            n_samples = int(row["duration_s"] * sample_rate)
            f0 = 150.0 + (idx * 25.0)
            samples = [0.25 * math.sin(2.0 * math.pi * f0 * (i / sample_rate)) for i in range(n_samples)]
            _write_wav_float(wav_path, samples, sample_rate=sample_rate)
            row["audio_path"] = str(wav_path.as_posix())
            row["sample_rate"] = sample_rate
            mf.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Created dummy VI+EN dataset ({len(rows)} items) -> {manifest_path}")
    return manifest_path


def _resample_linear(audio: Any, orig_sr: int, target_sr: int) -> Any:
    import numpy as np

    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    if orig_sr == target_sr or len(arr) < 2:
        return arr
    target_len = max(1, int(len(arr) * target_sr / float(orig_sr)))
    x_old = np.linspace(0.0, 1.0, len(arr))
    x_new = np.linspace(0.0, 1.0, target_len)
    return np.interp(x_new, x_old, arr).astype(np.float32)


def _stream_hf_dataset(
    dataset_name: str,
    config_name: str | None,
    split: str,
    lang: str,
    text_field: str,
    speaker_field: str,
    max_hours: float,
    out_audio_dir: Path,
    manifest_file: Any,
    target_sr: int = 24000,
    min_dur_s: float = 1.2,
    max_dur_s: float = 15.0,
) -> float:
    import soundfile as sf
    from datasets import Audio, load_dataset

    ds = load_dataset(dataset_name, config_name, split=split, streaming=True)
    ds = ds.cast_column("audio", Audio(sampling_rate=target_sr))

    collected_s = 0.0
    max_s = max_hours * 3600.0
    count = 0

    for idx, sample in enumerate(ds):
        if collected_s >= max_s:
            break
        audio_info = sample.get("audio")
        text = str(sample.get(text_field, "")).strip()
        if not audio_info or not text:
            continue

        arr = audio_info["array"]
        sr = int(audio_info.get("sampling_rate", target_sr))
        arr = _resample_linear(arr, sr, target_sr)
        dur_s = len(arr) / float(target_sr)
        if dur_s < min_dur_s or dur_s > max_dur_s:
            continue

        spk_raw = str(sample.get(speaker_field, f"{lang}_spk_{idx % 500}"))
        spk_id = f"{lang}_{spk_raw}"
        utt_id = f"{lang}_{dataset_name.split('/')[-1]}_{idx:07d}"
        wav_path = out_audio_dir / f"{utt_id}.wav"
        wav_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(wav_path), arr, target_sr, subtype="PCM_16")

        row = {
            "id": utt_id,
            "lang": lang,
            "speaker_id": spk_id,
            "text": text,
            "audio_path": str(wav_path.as_posix()),
            "sample_rate": target_sr,
            "duration_s": round(dur_s, 3),
            "source": dataset_name,
        }
        manifest_file.write(json.dumps(row, ensure_ascii=False) + "\n")
        collected_s += dur_s
        count += 1

    print(f"[{dataset_name}] Collected {count} clips ({collected_s / 3600.0:.2f} hours)")
    return collected_s


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stream and normalize open VI + EN TTS datasets for T4 distillation."
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data"), help="Output root directory.")
    parser.add_argument("--vi-dataset", type=str, default="capleaf/viVoice", help="HF Vietnamese TTS dataset.")
    parser.add_argument("--vi-config", type=str, default=None)
    parser.add_argument("--vi-split", type=str, default="train")
    parser.add_argument("--vi-text-field", type=str, default="text")
    parser.add_argument("--vi-speaker-field", type=str, default="channel")
    parser.add_argument("--max-hours-vi", type=float, default=30.0)

    parser.add_argument("--en-dataset", type=str, default="mythicinfinity/libritts_r", help="HF English TTS dataset.")
    parser.add_argument("--en-config", type=str, default="clean")
    parser.add_argument("--en-split", type=str, default="train.clean.100")
    parser.add_argument("--en-text-field", type=str, default="text_normalized")
    parser.add_argument("--en-speaker-field", type=str, default="speaker_id")
    parser.add_argument("--max-hours-en", type=float, default=30.0)

    parser.add_argument("--sample-rate", type=int, default=24000)
    parser.add_argument("--create-dummy", action="store_true", help="Create tiny dummy dataset for offline testing.")
    args = parser.parse_args()

    if args.create_dummy:
        _create_dummy_dataset(args.out_dir, sample_rate=args.sample_rate)
        return

    manifest_path = args.out_dir / "manifests" / "real_vi_en.jsonl"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    audio_dir = args.out_dir / "audio_real"

    with manifest_path.open("w", encoding="utf-8") as mf:
        if args.max_hours_vi > 0:
            _stream_hf_dataset(
                dataset_name=args.vi_dataset,
                config_name=args.vi_config,
                split=args.vi_split,
                lang="vi",
                text_field=args.vi_text_field,
                speaker_field=args.vi_speaker_field,
                max_hours=args.max_hours_vi,
                out_audio_dir=audio_dir / "vi",
                manifest_file=mf,
                target_sr=args.sample_rate,
            )
        if args.max_hours_en > 0:
            _stream_hf_dataset(
                dataset_name=args.en_dataset,
                config_name=args.en_config,
                split=args.en_split,
                lang="en",
                text_field=args.en_text_field,
                speaker_field=args.en_speaker_field,
                max_hours=args.max_hours_en,
                out_audio_dir=audio_dir / "en",
                manifest_file=mf,
                target_sr=args.sample_rate,
            )

    print(f"Real VI+EN manifest saved -> {manifest_path}")


if __name__ == "__main__":
    main()
