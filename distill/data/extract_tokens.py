from __future__ import annotations

import argparse
import hashlib
import json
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
            t_len = max(1, int(len(wav) * target_sr / float(sr)))
            x_old = np.linspace(0.0, 1.0, len(wav))
            x_new = np.linspace(0.0, 1.0, t_len)
            wav = np.interp(x_new, x_old, wav).astype(np.float32)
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
        encoded = mimi_model.encode(input_values, num_quantizers=num_codebooks)
        # encoded.audio_codes: [B, K, T]
        audio_codes = encoded.audio_codes.cpu().numpy().astype(np.int16)

    out_list: list[np.ndarray] = []
    for i in range(len(waves)):
        if padding_mask is not None:
            valid_samples = int(padding_mask[i].sum().item())
            valid_frames = max(1, int(round(valid_samples / float(target_sr) * 12.5)))
            out_list.append(audio_codes[i, :num_codebooks, :valid_frames])
        else:
            out_list.append(audio_codes[i, :num_codebooks, :])
    return out_list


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

        resolved_device = "cuda" if (device == "auto" and torch.cuda.is_available()) else (
            device if device != "auto" else "cpu"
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
                    "codes_path": str(npz_path.as_posix()),
                    "num_frames": int(codes.shape[1]),
                    "source": row.get("source", "dry_run"),
                }
            )
    else:
        for start in range(0, len(rows), batch_size):
            batch_rows = rows[start : start + batch_size]
            audio_paths = [Path(r["audio_path"]) for r in batch_rows]
            batch_codes = _encode_mimi_batch(
                audio_paths=audio_paths,
                mimi_model=mimi_model,
                feature_extractor=feature_extractor,
                device=resolved_device,
                num_codebooks=num_codebooks,
            )
            for row, codes in zip(batch_rows, batch_codes):
                utt_id = str(row["id"])
                npz_path = shards_dir / f"{utt_id}.npz"
                np.savez_compressed(npz_path, codes=codes)
                all_records.append(
                    {
                        "id": utt_id,
                        "lang": row.get("lang", "vi"),
                        "style": row.get("style", "neutral"),
                        "speaker_id": row.get("speaker_id", "default"),
                        "text": row["text"],
                        "codes_path": str(npz_path.as_posix()),
                        "num_frames": int(codes.shape[1]),
                        "source": row.get("source", "real"),
                    }
                )

    full_manifest = out_dir / "manifest.jsonl"
    train_manifest = out_dir / "train_shards.jsonl"
    val_manifest = out_dir / "val_shards.jsonl"

    n_val = max(1, int(len(all_records) * val_ratio)) if len(all_records) >= 10 else 0
    with (
        full_manifest.open("w", encoding="utf-8") as fm,
        train_manifest.open("w", encoding="utf-8") as tm,
        val_manifest.open("w", encoding="utf-8") as vm,
    ):
        for idx, rec in enumerate(all_records):
            line = json.dumps(rec, ensure_ascii=False) + "\n"
            fm.write(line)
            if idx < n_val:
                vm.write(line)
            else:
                tm.write(line)

    print(
        f"Extracted {len(all_records)} Mimi 12.5Hz token shards -> {full_manifest} "
        f"(train={len(all_records) - n_val}, val={n_val})"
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
