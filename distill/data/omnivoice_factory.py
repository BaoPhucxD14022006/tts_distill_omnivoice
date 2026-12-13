from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path
from typing import Any

from benchmark.metrics.intelligibility import compute_cer

# Official OmniVoice Voice Design attribute categories (comma-separated instruct string)
VOICE_DESIGN_GRID: dict[str, list[str]] = {
    "gender": ["female", "male"],
    "age": ["teenager", "young adult", "middle-aged", "elderly"],
    "pitch": ["low pitch", "moderate pitch", "high pitch"],
    "style": ["", "", "", "whisper"],  # ~25% whisper, 75% normal clear speech
    "en_accent": ["american accent", "british accent", "australian accent"],
}

PROMPT_TEMPLATES: list[dict[str, str]] = [
    {
        "lang": "vi-en",
        "style": "sales",
        "text": "Dạ bên em đang có flash sale cho {brand} giá ưu đãi chỉ {price}, anh nhập mã {code} để được freeship toàn quốc nhé.",
    },
    {
        "lang": "vi-en",
        "style": "neutral",
        "text": "Hệ thống đã tiếp nhận ticket hỗ trợ từ khách hàng {brand}, đội ngũ engineering sẽ deploy bản vá trong ít phút nữa.",
    },
    {
        "lang": "vi",
        "style": "cheerful",
        "text": "Chúc mừng chị đã nâng cấp thành công gói hội viên {brand}, ưu đãi hoàn tiền {price} bắt đầu áp dụng từ hôm nay.",
    },
    {
        "lang": "en",
        "style": "neutral",
        "text": "Your order with {brand} totaling {price} has been confirmed under reference {code}.",
    },
    {
        "lang": "vi",
        "style": "whisper",
        "text": "Bạn lưu ý giữ bí mật mã xác nhận {code} và không chia sẻ cho bất kỳ ai kể cả nhân viên ngân hàng.",
    },
    {
        "lang": "vi-en",
        "style": "sales",
        "text": "Chị chuyển khoản qua {brand} số tiền {price} rồi ghi chú mã đơn {code} giúp em để hệ thống auto confirm ngay ạ.",
    },
]

BRANDS = ["ShopeeFood", "Techcombank", "iPhone 16 Pro Max", "MoMo", "TikTok Shop", "Viettel", "L'Oreal Paris"]
PRICES = ["299k", "1 triệu 490 nghìn đồng", "29.99 dollars", "500k", "499k"]
CODES = ["GIAM50K", "DH2026", "VIPPRO99", "FREESHIP24", "ALPHA7"]

_VI_DIACRITIC_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]",
    re.IGNORECASE,
)


def _infer_lang(text: str) -> str:
    has_vi = bool(_VI_DIACRITIC_RE.search(text))
    if not has_vi:
        return "en"
    # Check if English-like words/brands appear inside Vietnamese text
    ascii_words = re.findall(r"\b[a-zA-Z]{3,}\b", text)
    if any(w.lower() in {"flash", "sale", "app", "voucher", "freeship", "pro", "max", "support", "deploy", "ticket", "auto", "cancel", "order", "podcast", "laptop"} for w in ascii_words):
        return "vi-en"
    return "vi"


def _load_text_source(text_file: Path | None) -> list[dict[str, str]]:
    if text_file is None:
        return []
    if not text_file.exists():
        raise FileNotFoundError(f"Text file not found: {text_file}")

    rows: list[dict[str, str]] = []
    with text_file.open("r", encoding="utf-8") as f:
        if text_file.suffix.lower() == ".jsonl":
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                txt = str(obj.get("text", "")).strip()
                if txt:
                    rows.append(
                        {
                            "text": txt,
                            "lang": str(obj.get("lang") or _infer_lang(txt)),
                            "style": str(obj.get("style") or "neutral"),
                        }
                    )
        else:
            for line in f:
                txt = line.strip()
                if txt:
                    rows.append({"text": txt, "lang": _infer_lang(txt), "style": "neutral"})
    return rows


def _make_speaker_profile(spk_idx: int, rng: random.Random, lang: str) -> dict[str, Any]:
    gender = rng.choice(VOICE_DESIGN_GRID["gender"])
    age = rng.choice(VOICE_DESIGN_GRID["age"])
    pitch = rng.choice(VOICE_DESIGN_GRID["pitch"])
    style = rng.choice(VOICE_DESIGN_GRID["style"])

    attrs = [gender, age, pitch]
    if style:
        attrs.append(style)
    if lang == "en":
        attrs.append(rng.choice(VOICE_DESIGN_GRID["en_accent"]))

    speed = round(rng.uniform(0.92, 1.08), 2)
    spk_id = f"omnivoice_{gender}_{age.replace(' ', '_')}_{spk_idx:04d}"
    return {
        "speaker_id": spk_id,
        "instruct": ", ".join(attrs),
        "speed": speed,
        "voice_style_tag": "whisper" if style == "whisper" else "neutral",
    }


def build_synthetic_prompts(
    num_samples: int,
    utts_per_speaker: int = 4,
    text_file: Path | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    custom_texts = _load_text_source(text_file)
    utts_per_spk = max(1, int(utts_per_speaker))

    prompts: list[dict[str, Any]] = []
    num_speakers = max(1, (num_samples + utts_per_spk - 1) // utts_per_spk)
    speaker_profiles: list[dict[str, Any]] = []

    for s_idx in range(num_speakers):
        lang_hint = "en" if (s_idx % 4 == 3) else "vi"
        speaker_profiles.append(_make_speaker_profile(s_idx, rng, lang=lang_hint))

    for idx in range(num_samples):
        spk_profile = speaker_profiles[idx // utts_per_spk]
        if custom_texts:
            src = custom_texts[idx % len(custom_texts)]
            text = src["text"]
            lang = src["lang"]
            style = src["style"]
        else:
            tpl = PROMPT_TEMPLATES[idx % len(PROMPT_TEMPLATES)]
            text = tpl["text"].format(
                brand=rng.choice(BRANDS),
                price=rng.choice(PRICES),
                code=rng.choice(CODES),
            )
            lang = tpl["lang"]
            style = tpl["style"]

        if spk_profile["voice_style_tag"] == "whisper":
            style = "whisper"

        prompts.append(
            {
                "id": f"syn_{idx:07d}",
                "lang": lang,
                "style": style,
                "speaker_id": spk_profile["speaker_id"],
                "voice_design": spk_profile["instruct"],
                "speed": spk_profile["speed"],
                "text": text,
            }
        )
    return prompts


def _load_existing_ids(manifest_path: Path) -> set[str]:
    if not manifest_path.exists():
        return set()
    seen: set[str] = set()
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                seen.add(json.loads(line)["id"])
            except Exception:
                continue
    return seen


def _to_numpy_audio(audio_out: Any) -> Any:
    import numpy as np

    item = audio_out[0] if isinstance(audio_out, (list, tuple)) else audio_out
    if hasattr(item, "detach"):
        item = item.detach().cpu().numpy()
    arr = np.asarray(item, dtype=np.float32).squeeze()
    return arr


def run_factory(
    out_dir: Path,
    num_samples: int,
    utts_per_speaker: int = 4,
    text_file: Path | None = None,
    model_id: str = "k2-fsa/OmniVoice",
    num_step: int = 16,
    device: str = "auto",
    asr_device: str = "cpu",
    cer_threshold: float = 0.15,
    skip_filter: bool = False,
    max_minutes: float | None = None,
    dry_run: bool = False,
    seed: int = 42,
) -> Path:
    """
    Generate diverse VI + EN + Code-switching synthetic data via OmniVoice 0.6B (FP16 on T4).
    Resumable: skips already-generated IDs in `synthetic_vi_en.jsonl`.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    audio_dir = out_dir / "audio_synthetic"
    audio_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifests" / "synthetic_vi_en.jsonl"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    seen_ids = _load_existing_ids(manifest_path)
    prompts = build_synthetic_prompts(
        num_samples=num_samples,
        utts_per_speaker=utts_per_speaker,
        text_file=text_file,
        seed=seed,
    )

    omnivoice_model = None
    whisper_asr = None
    if not dry_run:
        import soundfile as sf  # noqa: F401
        import torch
        from omnivoice import OmniVoice  # type: ignore

        resolved_device = (
            "cuda:0" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device)
        )
        dtype = torch.float16 if "cuda" in resolved_device else torch.float32
        print(f"Loading OmniVoice '{model_id}' on {resolved_device} ({dtype})...")
        omnivoice_model = OmniVoice.from_pretrained(model_id, device_map=resolved_device, dtype=dtype)

        if not skip_filter:
            try:
                from faster_whisper import WhisperModel  # type: ignore

                whisper_compute = "float16" if asr_device == "cuda" else "int8"
                print(f"Loading faster-whisper 'small' on {asr_device} ({whisper_compute})...")
                whisper_asr = WhisperModel("small", device=asr_device, compute_type=whisper_compute)
            except ImportError:
                print("[WARN] faster-whisper not installed; skipping CER quality filter.")
            except RuntimeError as exc:
                if asr_device == "cuda":
                    print(f"[WARN] Whisper CUDA init failed ({exc}); falling back to CPU int8.")
                    asr_device = "cpu"
                    from faster_whisper import WhisperModel  # type: ignore

                    whisper_asr = WhisperModel("small", device="cpu", compute_type="int8")
                else:
                    raise

    kept = 0
    filtered_out = 0
    start_wall = time.monotonic()

    with manifest_path.open("a", encoding="utf-8") as mf:
        for item in prompts:
            if item["id"] in seen_ids:
                continue

            if max_minutes is not None and ((time.monotonic() - start_wall) / 60.0) >= max_minutes:
                print(f"Reached --max-minutes ({max_minutes}m). Stopping cleanly; rerun to resume.")
                break

            wav_path = audio_dir / f"{item['id']}.wav"
            if dry_run:
                dur_s = round(max(1.5, len(item["text"].split()) * 0.25), 3)
                cer = 0.0
            else:
                import numpy as np
                import soundfile as sf

                audio_raw = omnivoice_model.generate(
                    text=item["text"],
                    instruct=item["voice_design"],
                    num_step=num_step,
                    speed=item["speed"],
                )
                wav_np = _to_numpy_audio(audio_raw)
                dur_s = round(len(wav_np) / 24000.0, 3)
                if dur_s < 0.8 or dur_s > 20.0:
                    filtered_out += 1
                    continue

                cer = 0.0
                if whisper_asr is not None:
                    # Resample 24kHz -> 16kHz for Whisper check
                    t_16k = max(1, int(len(wav_np) * 16000 / 24000.0))
                    wav_16k = np.interp(
                        np.linspace(0.0, 1.0, t_16k),
                        np.linspace(0.0, 1.0, len(wav_np)),
                        wav_np,
                    ).astype(np.float32)
                    w_lang = "vi" if item["lang"] == "vi" else ("en" if item["lang"] == "en" else None)
                    try:
                        segs, _ = whisper_asr.transcribe(wav_16k, language=w_lang, beam_size=1)
                    except RuntimeError as exc:
                        if asr_device == "cuda":
                            print(f"[WARN] Whisper CUDA transcribe failed ({exc}); switching permanently to CPU int8.")
                            from faster_whisper import WhisperModel  # type: ignore

                            asr_device = "cpu"
                            whisper_asr = WhisperModel("small", device="cpu", compute_type="int8")
                            segs, _ = whisper_asr.transcribe(wav_16k, language=w_lang, beam_size=1)
                        else:
                            raise
                    hyp = " ".join(s.text.strip() for s in segs).strip()
                    cer = round(compute_cer(item["text"], hyp), 4)
                    if cer > cer_threshold:
                        filtered_out += 1
                        continue

                sf.write(str(wav_path), wav_np, 24000, subtype="PCM_16")

            record = {
                **item,
                "audio_path": str(wav_path.as_posix()),
                "sample_rate": 24000,
                "duration_s": dur_s,
                "cer": cer,
                "source": "omnivoice_factory",
            }
            mf.write(json.dumps(record, ensure_ascii=False) + "\n")
            mf.flush()
            kept += 1
            if kept == 1 or kept % 25 == 0:
                print(f"[OmniVoice Factory] kept={kept}, filtered={filtered_out}")

    print(
        f"OmniVoice Factory complete: added {kept} clips (filtered={filtered_out}, skipped_existing={len(seen_ids)}) -> {manifest_path}"
    )
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="OmniVoice 0.6B Synthetic Voice Factory (VI+EN).")
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument("--num-samples", type=int, default=1000)
    parser.add_argument("--utts-per-speaker", type=int, default=4, help="Utterances per synthetic speaker for VC pairing.")
    parser.add_argument("--text-file", type=Path, default=None, help="Optional .txt or .jsonl custom sentences.")
    parser.add_argument("--model-id", type=str, default="k2-fsa/OmniVoice")
    parser.add_argument("--num-step", type=int, default=16, help="Diffusion steps (16 is ~2x faster than 32 on T4).")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--asr-device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda"],
        help="Device for faster-whisper CER filter (default 'cpu' to avoid libcublas conflicts and save VRAM).",
    )
    parser.add_argument("--cer-threshold", type=float, default=0.15)
    parser.add_argument("--skip-filter", action="store_true", help="Skip Whisper CER filter during generation.")
    parser.add_argument("--max-minutes", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    run_factory(
        out_dir=args.out_dir,
        num_samples=args.num_samples,
        utts_per_speaker=args.utts_per_speaker,
        text_file=args.text_file,
        model_id=args.model_id,
        num_step=args.num_step,
        device=args.device,
        asr_device=args.asr_device,
        cer_threshold=args.cer_threshold,
        skip_filter=args.skip_filter,
        max_minutes=args.max_minutes,
        dry_run=args.dry_run,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
