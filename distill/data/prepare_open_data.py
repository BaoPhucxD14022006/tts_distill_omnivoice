from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import unicodedata
import wave
from pathlib import Path
from typing import Any

_SPACE_RE = re.compile(r"\s+")
_FALLBACK_TEXT_FIELDS = ("text", "text_normalized", "sentence", "transcript", "transcription")
_FALLBACK_SPEAKER_FIELDS = ("speaker_id", "speaker", "channel", "client_id", "voice", "reader_id")
_DEFAULT_VIVOS_DATASETS = ("namfam/vivos-tts", "HaniAI/vivos-vi-asr", "quocanh34/viet_vivos")


def clean_tts_text(text: str) -> str:
    """Normalize Unicode NFC and collapse whitespace while strictly preserving punctuation and case."""
    text = unicodedata.normalize("NFC", str(text))
    return _SPACE_RE.sub(" ", text).strip()


def _pick_field(sample: dict[str, Any], preferred: str, fallbacks: tuple[str, ...]) -> Any:
    if preferred in sample and sample[preferred] is not None:
        return sample[preferred]
    for key in fallbacks:
        if key in sample and sample[key] is not None:
            return sample[key]
    return None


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
            "text": clean_tts_text("Xin chào quý khách, cảm ơn anh đã liên hệ tổng đài hỗ trợ khách hàng!"),
            "duration_s": 2.4,
            "source": "dummy_real",
        },
        {
            "id": "real_vi_02",
            "lang": "vi",
            "speaker_id": "real_spk_vi_01",
            "text": clean_tts_text("Đơn hàng của anh đang được giao bởi đối tác vận chuyển và sẽ tới trong hôm nay."),
            "duration_s": 2.6,
            "source": "dummy_real",
        },
        {
            "id": "real_en_01",
            "lang": "en",
            "speaker_id": "real_spk_en_01",
            "text": clean_tts_text("Welcome to our automated assistant. How can I help you with your order today?"),
            "duration_s": 2.5,
            "source": "dummy_real",
        },
        {
            "id": "real_en_02",
            "lang": "en",
            "speaker_id": "real_spk_en_01",
            "text": clean_tts_text("Your payment has been confirmed and your tracking code is ready in the app."),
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

    print(f"Created dummy VI+EN dataset ({len(rows)} items) -> {manifest_path}", flush=True)
    return manifest_path


def _to_mono_float32(audio: Any) -> Any:
    import numpy as np

    if hasattr(audio, "detach"):
        audio = audio.detach().cpu().numpy()
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2:
        # Collapse channels whether shape is [C, T] (torchcodec) or [T, C] (soundfile/datasets)
        if arr.shape[0] <= 8 and arr.shape[1] > 8:
            arr = arr.mean(axis=0)
        else:
            arr = arr.mean(axis=-1)
    elif arr.ndim > 2:
        arr = arr.reshape(-1)
    return arr.astype(np.float32)


def _extract_audio_array_and_sr(audio_info: Any, default_sr: int) -> tuple[Any, int]:
    """Handle both legacy datasets dict and datasets>=4 torchcodec AudioDecoder."""
    if hasattr(audio_info, "get_all_samples"):
        samples = audio_info.get_all_samples()
        sr = int(getattr(samples, "sample_rate", default_sr))
        return _to_mono_float32(samples.data), sr

    if isinstance(audio_info, dict):
        if "array" in audio_info and audio_info["array"] is not None:
            sr = int(audio_info.get("sampling_rate", default_sr))
            return _to_mono_float32(audio_info["array"]), sr
        if "bytes" in audio_info and audio_info["bytes"] is not None:
            import io
            import soundfile as sf

            arr, sr = sf.read(io.BytesIO(audio_info["bytes"]), dtype="float32")
            return _to_mono_float32(arr), int(sr)

    arr = audio_info["array"]
    try:
        sr = int(audio_info["sampling_rate"])
    except Exception:
        sr = int(getattr(audio_info, "sampling_rate", default_sr))
    return _to_mono_float32(arr), sr


def _resample_linear(audio: Any, orig_sr: int, target_sr: int) -> Any:
    """Anti-aliased resampling via torchaudio or scipy polyphase (with safe linear fallback)."""
    import numpy as np

    arr = _to_mono_float32(audio)
    if orig_sr == target_sr or len(arr) < 2:
        return arr
    try:
        import torch
        import torchaudio

        wav_t = torch.from_numpy(arr).unsqueeze(0)
        return torchaudio.functional.resample(wav_t, orig_freq=orig_sr, new_freq=target_sr).squeeze(0).numpy().astype(np.float32)
    except ImportError:
        try:
            from math import gcd
            from scipy.signal import resample_poly

            g = gcd(int(orig_sr), int(target_sr))
            return resample_poly(arr, int(target_sr) // g, int(orig_sr) // g).astype(np.float32)
        except ImportError:
            target_len = max(1, int(len(arr) * target_sr / float(orig_sr)))
            x_old = np.linspace(0.0, 1.0, len(arr))
            x_new = np.linspace(0.0, 1.0, target_len)
            return np.interp(x_new, x_old, arr).astype(np.float32)


def _passes_audio_quality(
    arr: Any,
    sample_rate: int,
    min_dur_s: float,
    max_dur_s: float,
    min_rms: float = 0.005,
    max_clip_ratio: float = 0.05,
) -> tuple[bool, float]:
    import numpy as np

    dur_s = len(arr) / float(sample_rate)
    if dur_s < min_dur_s or dur_s > max_dur_s or len(arr) == 0:
        return False, dur_s
    rms = float(np.sqrt(np.mean(np.square(arr))))
    if rms < min_rms:
        return False, dur_s
    clip_ratio = float(np.mean(np.abs(arr) >= 0.99))
    if clip_ratio > max_clip_ratio:
        return False, dur_s
    return True, dur_s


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

    print(f"[{dataset_name}] Streaming up to {max_hours:.2f}h (split={split})...", flush=True)
    collected_s = 0.0
    max_s = max_hours * 3600.0
    count = 0
    rejected = 0
    error_logs = 0
    ds_tag = dataset_name.split("/")[-1]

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
            arr, sr = _extract_audio_array_and_sr(audio_info, target_sr)
            arr = _resample_linear(arr, sr, target_sr)
            ok, dur_s = _passes_audio_quality(arr, target_sr, min_dur_s=min_dur_s, max_dur_s=max_dur_s)
            if not ok:
                rejected += 1
                continue

            spk_raw = _pick_field(sample, speaker_field, _FALLBACK_SPEAKER_FIELDS)
            spk_str = str(spk_raw) if spk_raw is not None else f"utt_{idx}"
            spk_id = f"{lang}_{ds_tag}_{spk_str}"
            utt_id = f"{lang}_{ds_tag}_{idx:07d}"
            wav_path = out_audio_dir / f"{utt_id}.wav"
            wav_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(wav_path), arr, target_sr, subtype="PCM_16")
        except Exception as exc:
            rejected += 1
            if error_logs < 5:
                print(f"[{dataset_name}] Skipping sample {idx} due to audio error: {exc}", flush=True)
                error_logs += 1
            continue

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
        if count % 500 == 0:
            manifest_file.flush()
            print(f"[{dataset_name}] collected={count} ({collected_s / 3600.0:.2f}h), filtered={rejected}", flush=True)

    manifest_file.flush()
    print(f"[{dataset_name}] Collected {count} clips ({collected_s / 3600.0:.2f} hours, filtered={rejected})", flush=True)
    return collected_s


def extract_vivos_refs(
    num_refs: int,
    refs_dir: Path,
    target_sr: int = 24000,
    split: str = "test",
    dataset_name: str = "namfam/vivos-tts",
) -> Path:
    """Extract clean distinct-speaker reference WAVs from a Parquet VIVOS dataset for Zero-shot VC eval."""
    import soundfile as sf
    from datasets import Audio, load_dataset

    refs_dir.mkdir(parents=True, exist_ok=True)
    manifest_out = refs_dir / "vivos_eval_refs.jsonl"

    candidates = list(dict.fromkeys([dataset_name, *_DEFAULT_VIVOS_DATASETS]))
    ds = None
    active_dataset = dataset_name
    last_exc: Exception | None = None
    for cand in candidates:
        try:
            print(f"[VIVOS Eval Refs] Streaming {cand} (split={split})...", flush=True)
            ds_cand = load_dataset(cand, split=split, streaming=True)
            ds = ds_cand.cast_column("audio", Audio(sampling_rate=target_sr))
            active_dataset = cand
            break
        except Exception as exc:
            last_exc = exc
            print(f"[VIVOS Eval Refs] Could not load {cand}: {exc}", flush=True)

    if ds is None:
        assert last_exc is not None
        raise last_exc

    seen_speakers: set[str] = set()
    saved = 0
    with manifest_out.open("w", encoding="utf-8") as mf:
        for idx, sample in enumerate(ds):
            if saved >= num_refs:
                break
            spk_raw = _pick_field(sample, "speaker_id", _FALLBACK_SPEAKER_FIELDS)
            spk_id = str(spk_raw) if spk_raw is not None else f"vivos_spk_{idx}"
            if spk_id in seen_speakers:
                continue

            audio_info = sample.get("audio")
            raw_text = _pick_field(sample, "sentence", _FALLBACK_TEXT_FIELDS)
            text = clean_tts_text(raw_text) if raw_text else ""
            if audio_info is None or not text:
                continue

            try:
                raw_arr, orig_sr = _extract_audio_array_and_sr(audio_info, target_sr)
                arr = _resample_linear(raw_arr, orig_sr, target_sr)
                ok, dur_s = _passes_audio_quality(
                    arr, target_sr, min_dur_s=2.8, max_dur_s=7.0, min_rms=0.008, max_clip_ratio=0.02
                )
                if not ok:
                    continue

                wav_path = refs_dir / f"vivos_ref_{saved + 1:02d}_{spk_id}.wav"
                sf.write(str(wav_path), arr, target_sr, subtype="PCM_16")
            except Exception:
                continue

            seen_speakers.add(spk_id)
            saved += 1
            mf.write(
                json.dumps(
                    {
                        "id": f"vivos_ref_{saved:02d}",
                        "speaker_id": f"vivos_{spk_id}",
                        "text": text,
                        "ref_audio": wav_path.name,
                        "duration_s": round(dur_s, 3),
                        "sample_rate": target_sr,
                        "source": active_dataset,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    print(f"[VIVOS Eval Refs] Extracted {saved} unseen speaker references ({active_dataset}) -> {manifest_out}", flush=True)
    return manifest_out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stream and normalize open VI + EN TTS datasets for T4 distillation."
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data"), help="Output root directory.")
    parser.add_argument("--vi-dataset", type=str, default="JayLL13/vivoice-relabeled", help="HF Vietnamese TTS dataset.")
    parser.add_argument("--vi-config", type=str, default=None)
    parser.add_argument("--vi-split", type=str, default="train")
    parser.add_argument("--vi-text-field", type=str, default="text")
    parser.add_argument("--vi-speaker-field", type=str, default="channel")
    parser.add_argument("--max-hours-vi", type=float, default=25.0)

    parser.add_argument("--phoaudiobook-hours", type=float, default=0.0, help="Optional hours from thivux/phoaudiobook.")
    parser.add_argument("--phoaudiobook-dataset", type=str, default="thivux/phoaudiobook")
    parser.add_argument("--phoaudiobook-split", type=str, default="train")
    parser.add_argument("--phoaudiobook-text-field", type=str, default="text")
    parser.add_argument("--phoaudiobook-speaker-field", type=str, default="speaker")

    parser.add_argument("--en-dataset", type=str, default="mythicinfinity/libritts_r", help="HF English TTS dataset.")
    parser.add_argument("--en-config", type=str, default="clean")
    parser.add_argument("--en-split", type=str, default="train.clean.100")
    parser.add_argument("--en-text-field", type=str, default="text_normalized")
    parser.add_argument("--en-speaker-field", type=str, default="speaker_id")
    parser.add_argument("--max-hours-en", type=float, default=25.0)

    parser.add_argument("--extract-vivos-refs", type=int, default=0, help="Extract N distinct VIVOS test speakers for eval.")
    parser.add_argument("--vivos-refs-dir", type=Path, default=Path("benchmark/dataset/refs"))
    parser.add_argument(
        "--vivos-dataset",
        type=str,
        default="namfam/vivos-tts",
        help="Parquet HF dataset for VIVOS eval refs (with automatic fallback mirrors).",
    )

    parser.add_argument("--sample-rate", type=int, default=24000)
    parser.add_argument("--create-dummy", action="store_true", help="Create tiny dummy dataset for offline testing.")
    args = parser.parse_args()

    if args.create_dummy:
        _create_dummy_dataset(args.out_dir, sample_rate=args.sample_rate)
        return

    if args.extract_vivos_refs > 0:
        extract_vivos_refs(
            num_refs=args.extract_vivos_refs,
            refs_dir=args.vivos_refs_dir,
            target_sr=args.sample_rate,
            dataset_name=args.vivos_dataset,
        )

    if args.max_hours_vi <= 0 and args.phoaudiobook_hours <= 0 and args.max_hours_en <= 0:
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
        if args.phoaudiobook_hours > 0:
            _stream_hf_dataset(
                dataset_name=args.phoaudiobook_dataset,
                config_name=None,
                split=args.phoaudiobook_split,
                lang="vi",
                text_field=args.phoaudiobook_text_field,
                speaker_field=args.phoaudiobook_speaker_field,
                max_hours=args.phoaudiobook_hours,
                out_audio_dir=audio_dir / "phoaudiobook",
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

    print(f"Real VI+EN manifest saved -> {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
    # Bypass Py_Finalize/threading._shutdown deadlocks from datasets>=4 streaming threads (fsspec/pyarrow/torchcodec) after early break.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
