from __future__ import annotations

import argparse
import functools
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tokenizers import Tokenizer
from torch.utils.data import DataLoader, Dataset

from distill.config import ModelConfig, TrainConfig
from distill.data.tokenizer_vi_en import encode_prompt
from distill.model import OmniMTPModel


def _load_records(paths: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"Shard manifest not found: {p}")
        manifest_dir = str(p.parent)
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    row = json.loads(line)
                    row["_manifest_dir"] = manifest_dir
                    rows.append(row)
    return rows


def _resolve_codes_path(rec: dict[str, Any]) -> Path:
    raw = Path(rec["codes_path"])
    if raw.is_absolute():
        if raw.exists():
            return raw
        raise FileNotFoundError(f"Could not locate absolute codes shard '{raw}'.")
    manifest_dir = rec.get("_manifest_dir")
    if manifest_dir:
        candidate = Path(manifest_dir) / raw
        if candidate.exists():
            return candidate
    if raw.exists():
        return raw
    raise FileNotFoundError(f"Could not locate codes shard '{raw}' (manifest_dir={manifest_dir}).")


def _seed_dataloader_worker(worker_id: int) -> None:
    worker_info = torch.utils.data.get_worker_info()
    if worker_info is not None and hasattr(worker_info.dataset, "rng"):
        base_seed = int(getattr(worker_info.dataset, "seed", 42))
        worker_info.dataset.rng = random.Random(base_seed + worker_id * 10007 + 1)


class DistillTokenDataset(Dataset):
    """
    Loads pre-extracted Mimi RVQ shards and dynamically pairs (ref_audio, target_audio)
    from the same speaker for Zero-shot Voice Cloning.
    """

    def __init__(
        self,
        records: list[dict[str, Any]],
        tokenizer: Tokenizer,
        max_ref_frames: int = 62,  # ~5.0s at 12.5 Hz
        max_target_frames: int = 250,  # ~20s at 12.5 Hz
        prompt_drop_prob: float = 0.15,
        is_val: bool = False,
        seed: int = 42,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_ref_frames = max_ref_frames
        self.max_target_frames = max_target_frames
        self.is_val = bool(is_val)
        self.seed = int(seed)
        self.prompt_drop_prob = 0.0 if self.is_val else float(prompt_drop_prob)
        self.rng = random.Random(self.seed)

        # Filter clips exceeding max_target_frames to avoid teaching fake mid-sentence EOS
        filtered = [
            rec for rec in records
            if not isinstance(rec.get("num_frames"), (int, float)) or int(rec["num_frames"]) <= max_target_frames
        ]
        if len(filtered) < len(records) and filtered:
            print(
                f"[Dataset] Filtered {len(records) - len(filtered)} clips with num_frames > {max_target_frames} "
                f"(kept {len(filtered)}).",
                flush=True,
            )
            self.records = filtered
        else:
            self.records = records

        self.by_speaker: dict[str, list[int]] = {}
        for idx, rec in enumerate(self.records):
            spk = str(rec.get("speaker_id", "default"))
            self.by_speaker.setdefault(spk, []).append(idx)

        # Log speaker & reference-pairing coverage so channel-based / singleton datasets are visible upfront
        multi_spk = sum(1 for idxs in self.by_speaker.values() if len(idxs) >= 2)
        pairable_clips = sum(len(idxs) for idxs in self.by_speaker.values() if len(idxs) >= 2)
        split_tag = "VAL" if self.is_val else "TRAIN"
        pct_pairable = (100.0 * pairable_clips / len(self.records)) if self.records else 0.0
        print(
            f"[Dataset/{split_tag}] clips={len(self.records)} | speakers={len(self.by_speaker)} "
            f"(>=2 utts: {multi_spk}) | pairable_for_VC={pairable_clips} ({pct_pairable:.1f}%)",
            flush=True,
        )

    def __len__(self) -> int:
        return len(self.records)

    def _load_codes(self, rec: dict[str, Any]) -> torch.Tensor:
        resolved = _resolve_codes_path(rec)
        with np.load(resolved) as data:
            arr = data["codes"]  # [K, T]
        # Transpose to [T, K]
        return torch.from_numpy(arr.T.copy()).long()

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rec = self.records[idx]
        raw_target = self._load_codes(rec)
        target_truncated = raw_target.shape[0] > self.max_target_frames
        target_codes = raw_target[: self.max_target_frames]
        num_cb = target_codes.shape[1]

        spk = str(rec.get("speaker_id", "default"))
        cur_id = rec.get("id")
        cur_path = rec.get("codes_path")
        candidates = [
            c
            for c in self.by_speaker.get(spk, [])
            if c != idx
            and (self.records[c].get("id") != cur_id or self.records[c].get("codes_path") != cur_path)
        ]

        # Only pair a distinct utterance from the same speaker; include BOTH ref_text & ref_audio for 1-shot VC alignment.
        # Validation uses a deterministic per-index RNG so val_select_loss is identical across repeated evals.
        item_rng = random.Random(self.seed + idx) if self.is_val else self.rng
        if candidates and (self.is_val or item_rng.random() >= self.prompt_drop_prob):
            ref_rec = self.records[item_rng.choice(candidates)]
            ref_codes = self._load_codes(ref_rec)[: self.max_ref_frames]
            ref_text_ids = encode_prompt(
                self.tokenizer,
                text=ref_rec["text"],
                lang=ref_rec.get("lang", "vi"),
                style=ref_rec.get("style", "neutral"),
            )[:256]
            ref_text_tensor = torch.tensor(ref_text_ids, dtype=torch.long)
        else:
            ref_codes = torch.empty((0, num_cb), dtype=torch.long)
            ref_text_tensor = torch.empty((0,), dtype=torch.long)

        text_ids = encode_prompt(
            self.tokenizer,
            text=rec["text"],
            lang=rec.get("lang", "vi"),
            style=rec.get("style", "neutral"),
        )[:512]
        text_tensor = torch.tensor(text_ids, dtype=torch.long)

        return {
            "text_ids": text_tensor,
            "ref_text_ids": ref_text_tensor,
            "ref_codes": ref_codes,
            "target_codes": target_codes,
            "target_truncated": torch.tensor(target_truncated, dtype=torch.bool),
        }


def build_mixed_records(
    data_manifest: list[Path] | None,
    real_manifest: Path | None,
    synthetic_manifest: Path | None,
    real_ratio: float = 0.6,
    seed: int = 42,
) -> list[dict[str, Any]]:
    if real_manifest and synthetic_manifest:
        real_rows = _load_records([real_manifest])
        syn_rows = _load_records([synthetic_manifest])
        if not real_rows or not syn_rows:
            return real_rows + syn_rows
        # Preserve 100% of both datasets and oversample the smaller split to match target real:synthetic ratio
        ratio = min(0.99, max(0.01, float(real_ratio)))
        rng = random.Random(seed)
        real_shuffled = list(real_rows)
        syn_shuffled = list(syn_rows)
        rng.shuffle(real_shuffled)
        rng.shuffle(syn_shuffled)
        total = max(
            math.ceil(len(real_shuffled) / ratio),
            math.ceil(len(syn_shuffled) / (1.0 - ratio)),
        )
        n_real = max(len(real_shuffled), int(round(total * ratio)))
        n_syn = max(len(syn_shuffled), int(round(total * (1.0 - ratio))))
        mixed = [real_shuffled[i % len(real_shuffled)] for i in range(n_real)] + [
            syn_shuffled[i % len(syn_shuffled)] for i in range(n_syn)
        ]
        rng.shuffle(mixed)
        print(
            f"[Mix] real={len(real_rows)}->{n_real} ({100.0 * n_real / len(mixed):.1f}%) | "
            f"synthetic={len(syn_rows)}->{n_syn} ({100.0 * n_syn / len(mixed):.1f}%) | "
            f"total_per_epoch={len(mixed)}",
            flush=True,
        )
        return mixed

    if not data_manifest:
        raise ValueError("Provide --data-manifest or both --real-manifest and --synthetic-manifest.")
    return _load_records(data_manifest)


def collate_distill_batch(batch: list[dict[str, torch.Tensor]], pad_audio_id: int) -> dict[str, torch.Tensor]:
    bsz = len(batch)
    num_cb = batch[0]["target_codes"].shape[1]
    max_text = max(b["text_ids"].shape[0] for b in batch)
    max_ref_text = max(1, max(b["ref_text_ids"].shape[0] for b in batch))
    max_ref = max(1, max(b["ref_codes"].shape[0] for b in batch))
    max_tgt = max(b["target_codes"].shape[0] for b in batch)

    text_ids = torch.zeros((bsz, max_text), dtype=torch.long)
    ref_text_ids = torch.zeros((bsz, max_ref_text), dtype=torch.long)
    ref_codes = torch.full((bsz, max_ref, num_cb), pad_audio_id, dtype=torch.long)
    target_codes = torch.full((bsz, max_tgt, num_cb), pad_audio_id, dtype=torch.long)
    text_lens = torch.zeros(bsz, dtype=torch.long)
    ref_text_lens = torch.zeros(bsz, dtype=torch.long)
    ref_lens = torch.zeros(bsz, dtype=torch.long)
    target_lens = torch.zeros(bsz, dtype=torch.long)
    target_truncated = torch.zeros(bsz, dtype=torch.bool)

    for i, b in enumerate(batch):
        tx_l = b["text_ids"].shape[0]
        rtx_l = b["ref_text_ids"].shape[0]
        r_l = b["ref_codes"].shape[0]
        tg_l = b["target_codes"].shape[0]
        text_ids[i, :tx_l] = b["text_ids"]
        if rtx_l > 0:
            ref_text_ids[i, :rtx_l] = b["ref_text_ids"]
        if r_l > 0:
            ref_codes[i, :r_l, :] = b["ref_codes"]
        target_codes[i, :tg_l, :] = b["target_codes"]
        text_lens[i] = tx_l
        ref_text_lens[i] = rtx_l
        ref_lens[i] = r_l
        target_lens[i] = tg_l
        target_truncated[i] = b["target_truncated"]

    return {
        "text_ids": text_ids,
        "ref_text_ids": ref_text_ids,
        "ref_codes": ref_codes,
        "target_codes": target_codes,
        "text_lens": text_lens,
        "ref_text_lens": ref_text_lens,
        "ref_lens": ref_lens,
        "target_lens": target_lens,
        "target_truncated": target_truncated,
    }


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def _save_checkpoint(
    output_dir: Path,
    step: int,
    model: OmniMTPModel,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    keep_last_k: int = 3,
    best_val_loss: float = float("inf"),
    no_improve_evals: int = 0,
    filename: str | None = None,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "model_cfg": model_cfg.to_dict(),
        "train_cfg": train_cfg.to_dict(),
        "best_val_loss": best_val_loss,
        "no_improve_evals": no_improve_evals,
        "torch_rng": torch.get_rng_state(),
        "py_rng": random.getstate(),
        "np_rng": np.random.get_state(),
    }
    if filename is not None:
        target = output_dir / filename
        torch.save(payload, target)
        return target

    ckpt_step = output_dir / f"checkpoint_step_{step:07d}.pt"
    ckpt_latest = output_dir / "checkpoint_latest.pt"
    torch.save(payload, ckpt_step)
    torch.save(payload, ckpt_latest)

    existing = sorted(output_dir.glob("checkpoint_step_*.pt"))
    if len(existing) > keep_last_k:
        for old in existing[: len(existing) - keep_last_k]:
            old.unlink(missing_ok=True)

    return ckpt_latest


@torch.no_grad()
def _evaluate_val_loss(
    model: OmniMTPModel,
    val_loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    cb0_weight: float,
    mtp_weight: float,
    label_smoothing: float = 0.0,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_cb0 = 0.0
    total_mtp = 0.0
    total_cb12 = 0.0
    total_cb37 = 0.0
    n_batches = 0
    for batch in val_loader:
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            losses = model.compute_loss(
                text_ids=batch["text_ids"].to(device),
                ref_audio_codes=batch["ref_codes"].to(device),
                target_audio_codes=batch["target_codes"].to(device),
                text_lens=batch["text_lens"].to(device),
                ref_lens=batch["ref_lens"].to(device),
                target_lens=batch["target_lens"].to(device),
                ref_text_ids=batch["ref_text_ids"].to(device),
                ref_text_lens=batch["ref_text_lens"].to(device),
                target_truncated=batch["target_truncated"].to(device),
                cb0_weight=cb0_weight,
                mtp_weight=mtp_weight,
                label_smoothing=label_smoothing,
            )
        total_loss += float(losses["loss"].item())
        total_cb0 += float(losses["loss_cb0"].item())
        total_mtp += float(losses["loss_mtp"].item())
        total_cb12 += float(losses["loss_cb12"].item())
        total_cb37 += float(losses["loss_cb37"].item())
        n_batches += 1
    model.train()
    denom = float(max(1, n_batches))
    v_cb0 = total_cb0 / denom
    v_cb12 = total_cb12 / denom
    return {
        "val_loss": total_loss / denom,
        "val_select_loss": v_cb0 + 0.5 * v_cb12,
        "val_cb0": v_cb0,
        "val_cb12": v_cb12,
        "val_cb37": total_cb37 / denom,
        "val_mtp": total_mtp / denom,
    }


def train_sft(
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    records: list[dict[str, Any]],
    tokenizer: Tokenizer,
    output_dir: Path,
    device_arg: str = "auto",
    resume: str | None = "auto",
    val_records: list[dict[str, Any]] | None = None,
    eval_every: int = 250,
    early_stop_patience: int = 0,
) -> Path:
    if not records:
        raise ValueError(
            "Training dataset has 0 records. Check that token extraction produced non-empty shards before running SFT."
        )

    torch.manual_seed(train_cfg.seed)
    random.seed(train_cfg.seed)
    np.random.seed(train_cfg.seed)

    if device_arg == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_arg)

    use_amp = device.type == "cuda" and train_cfg.precision == "fp16"

    model = OmniMTPModel(model_cfg).to(device)
    model.set_gradient_checkpointing(train_cfg.gradient_checkpointing and device.type == "cuda")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg.lr,
        weight_decay=train_cfg.weight_decay,
        betas=(0.9, 0.95),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_step = 0
    best_val_loss = float("inf")
    no_improve_evals = 0
    resume_path: Path | None = None
    if resume == "auto":
        candidate = output_dir / "checkpoint_latest.pt"
        if candidate.exists():
            resume_path = candidate
    elif resume and resume.lower() != "none":
        resume_path = Path(resume)

    if resume_path is not None and resume_path.exists():
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        start_step = int(ckpt["step"])
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        no_improve_evals = int(ckpt.get("no_improve_evals", 0))
        if "torch_rng" in ckpt:
            torch.set_rng_state(ckpt["torch_rng"].cpu())
        if "py_rng" in ckpt:
            random.setstate(ckpt["py_rng"])
        if "np_rng" in ckpt:
            np.random.set_state(ckpt["np_rng"])
        print(f"Resumed SFT from {resume_path} at step {start_step}", flush=True)

    dataset = DistillTokenDataset(
        records=records,
        tokenizer=tokenizer,
        prompt_drop_prob=train_cfg.prompt_drop_prob,
        is_val=False,
        seed=train_cfg.seed,
    )
    collate_fn = functools.partial(collate_distill_batch, pad_audio_id=model_cfg.audio_pad_id)
    effective_workers = max(0, int(train_cfg.num_workers))
    if os.name == "nt" and device.type == "cpu":
        effective_workers = 0
    pin_mem = device.type == "cuda"

    loader = DataLoader(
        dataset,
        batch_size=train_cfg.batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=effective_workers,
        pin_memory=pin_mem,
        persistent_workers=(effective_workers > 0),
        worker_init_fn=_seed_dataloader_worker if effective_workers > 0 else None,
        collate_fn=collate_fn,
    )

    val_loader: DataLoader | None = None
    if val_records:
        val_ds = DistillTokenDataset(
            records=val_records,
            tokenizer=tokenizer,
            prompt_drop_prob=0.0,
            is_val=True,
            seed=train_cfg.seed,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=train_cfg.batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=effective_workers,
            pin_memory=pin_mem,
            persistent_workers=(effective_workers > 0),
            collate_fn=collate_fn,
        )

    model.train()
    step = start_step
    micro_step = 0
    accum_loss = 0.0
    accum_cb0 = 0.0
    accum_cb12 = 0.0
    accum_mtp = 0.0
    start_wall = time.monotonic()

    optimizer.zero_grad(set_to_none=True)
    while step < train_cfg.max_steps:
        for batch in loader:
            if step >= train_cfg.max_steps:
                break

            if train_cfg.max_minutes is not None:
                elapsed_min = (time.monotonic() - start_wall) / 60.0
                if elapsed_min >= train_cfg.max_minutes:
                    saved = _save_checkpoint(
                        output_dir,
                        step,
                        model,
                        optimizer,
                        scaler,
                        model_cfg,
                        train_cfg,
                        train_cfg.keep_last_k,
                        best_val_loss=best_val_loss,
                        no_improve_evals=no_improve_evals,
                    )
                    print(f"Reached --max-minutes ({train_cfg.max_minutes}m). Saved cleanly -> {saved}", flush=True)
                    return saved

            text_ids = batch["text_ids"].to(device)
            ref_text_ids = batch["ref_text_ids"].to(device)
            ref_codes = batch["ref_codes"].to(device)
            target_codes = batch["target_codes"].to(device)
            text_lens = batch["text_lens"].to(device)
            ref_text_lens = batch["ref_text_lens"].to(device)
            ref_lens = batch["ref_lens"].to(device)
            target_lens = batch["target_lens"].to(device)
            target_truncated = batch["target_truncated"].to(device)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                losses = model.compute_loss(
                    text_ids=text_ids,
                    ref_audio_codes=ref_codes,
                    target_audio_codes=target_codes,
                    text_lens=text_lens,
                    ref_lens=ref_lens,
                    target_lens=target_lens,
                    ref_text_ids=ref_text_ids,
                    ref_text_lens=ref_text_lens,
                    target_truncated=target_truncated,
                    cb0_weight=train_cfg.cb0_loss_weight,
                    mtp_weight=train_cfg.mtp_loss_weight,
                    label_smoothing=train_cfg.label_smoothing,
                )
                scaled_loss = losses["loss"] / float(train_cfg.grad_accum_steps)

            scaler.scale(scaled_loss).backward()
            accum_loss += float(losses["loss"].item())
            accum_cb0 += float(losses["loss_cb0"].item())
            accum_cb12 += float(losses["loss_cb12"].item())
            accum_mtp += float(losses["loss_mtp"].item())
            micro_step += 1

            if micro_step % train_cfg.grad_accum_steps == 0:
                lr_now = _cosine_lr(
                    step=step,
                    total_steps=train_cfg.max_steps,
                    warmup_steps=train_cfg.warmup_steps,
                    max_lr=train_cfg.lr,
                    min_lr=train_cfg.min_lr,
                )
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_now

                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

                step += 1
                if step % train_cfg.log_every_steps == 0 or step == 1 or step == train_cfg.max_steps:
                    denom = float(train_cfg.grad_accum_steps)
                    print(
                        f"[SFT] step={step}/{train_cfg.max_steps} "
                        f"loss={accum_loss / denom:.4f} "
                        f"cb0={accum_cb0 / denom:.4f} "
                        f"cb12={accum_cb12 / denom:.4f} "
                        f"mtp={accum_mtp / denom:.4f} "
                        f"lr={lr_now:.2e}",
                        flush=True,
                    )
                accum_loss = 0.0
                accum_cb0 = 0.0
                accum_cb12 = 0.0
                accum_mtp = 0.0

                if step % train_cfg.save_every_steps == 0:
                    _save_checkpoint(
                        output_dir,
                        step,
                        model,
                        optimizer,
                        scaler,
                        model_cfg,
                        train_cfg,
                        train_cfg.keep_last_k,
                        best_val_loss=best_val_loss,
                        no_improve_evals=no_improve_evals,
                    )

                if val_loader is not None and eval_every > 0 and (step % eval_every == 0):
                    val_metrics = _evaluate_val_loss(
                        model=model,
                        val_loader=val_loader,
                        device=device,
                        use_amp=use_amp,
                        cb0_weight=train_cfg.cb0_loss_weight,
                        mtp_weight=train_cfg.mtp_loss_weight,
                        label_smoothing=train_cfg.label_smoothing,
                    )
                    # Select best checkpoint & early-stop on val_cb0 + 0.5*val_cb12 (pronunciation + timbre)
                    # so high-entropy cb3..cb7 noise never terminates training prematurely.
                    vloss = val_metrics["val_select_loss"]
                    if vloss < best_val_loss:
                        best_val_loss = vloss
                        no_improve_evals = 0
                        best_path = _save_checkpoint(
                            output_dir,
                            step,
                            model,
                            optimizer,
                            scaler,
                            model_cfg,
                            train_cfg,
                            train_cfg.keep_last_k,
                            best_val_loss=best_val_loss,
                            no_improve_evals=no_improve_evals,
                            filename="checkpoint_best.pt",
                        )
                        print(
                            f"[VAL] step={step} sel={vloss:.4f} (NEW BEST -> {best_path.name}) "
                            f"cb0={val_metrics['val_cb0']:.4f} cb12={val_metrics['val_cb12']:.4f} "
                            f"cb37={val_metrics['val_cb37']:.4f} total={val_metrics['val_loss']:.4f}",
                            flush=True,
                        )
                    else:
                        no_improve_evals += 1
                        print(
                            f"[VAL] step={step} sel={vloss:.4f} (best={best_val_loss:.4f}, "
                            f"no_improve={no_improve_evals}/{early_stop_patience or '-'}) "
                            f"cb0={val_metrics['val_cb0']:.4f} cb12={val_metrics['val_cb12']:.4f} "
                            f"cb37={val_metrics['val_cb37']:.4f} total={val_metrics['val_loss']:.4f}",
                            flush=True,
                        )
                        if early_stop_patience > 0 and no_improve_evals >= early_stop_patience:
                            final_ckpt = _save_checkpoint(
                                output_dir,
                                step,
                                model,
                                optimizer,
                                scaler,
                                model_cfg,
                                train_cfg,
                                train_cfg.keep_last_k,
                                best_val_loss=best_val_loss,
                                no_improve_evals=no_improve_evals,
                            )
                            print(f"Early stopping triggered at step {step} (best_val_loss={best_val_loss:.4f}).", flush=True)
                            return final_ckpt

    final_ckpt = _save_checkpoint(
        output_dir,
        step,
        model,
        optimizer,
        scaler,
        model_cfg,
        train_cfg,
        train_cfg.keep_last_k,
        best_val_loss=best_val_loss,
        no_improve_evals=no_improve_evals,
    )
    print(f"SFT training finished at step {step}. Latest checkpoint -> {final_ckpt}", flush=True)
    return final_ckpt


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 SFT Distillation for Omni-MTP-VIEN-55M (T4/CPU).")
    parser.add_argument("--preset", type=str, default="omni_mtp_55m", choices=["omni_mtp_55m", "tiny_smoke"])
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--precision", type=str, default="fp16", choices=["fp16", "fp32"])
    parser.add_argument("--data-manifest", nargs="*", type=Path, default=None)
    parser.add_argument("--val-manifest", nargs="*", type=Path, default=None)
    parser.add_argument("--real-manifest", type=Path, default=None)
    parser.add_argument("--synthetic-manifest", type=Path, default=None)
    parser.add_argument("--real-ratio", type=float, default=0.6)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/omni_mtp_sft"))

    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=12000)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--early-stop-patience", type=int, default=0, help="Stop after N non-improving val evals (0=off).")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--warmup-steps", type=int, default=400)
    parser.add_argument("--dropout", type=float, default=None, help="Override ModelConfig dropout.")
    parser.add_argument("--label-smoothing", type=float, default=0.02)
    parser.add_argument("--prompt-drop-prob", type=float, default=0.15)
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader workers (2-4 recommended on Kaggle T4).")
    parser.add_argument("--max-minutes", type=float, default=None)
    parser.add_argument("--no-grad-ckpt", action="store_true")
    parser.add_argument("--resume", type=str, default="auto")
    args = parser.parse_args()

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    model_cfg = ModelConfig.from_preset(args.preset)
    model_cfg.vocab_size = tokenizer.get_vocab_size()
    if args.dropout is not None:
        model_cfg.dropout = float(args.dropout)

    train_cfg = TrainConfig(
        precision=args.precision,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        gradient_checkpointing=not args.no_grad_ckpt,
        lr=args.lr,
        warmup_steps=args.warmup_steps,
        label_smoothing=args.label_smoothing,
        prompt_drop_prob=args.prompt_drop_prob,
        max_steps=args.max_steps,
        save_every_steps=args.save_every,
        log_every_steps=args.log_every,
        num_workers=args.num_workers,
        max_minutes=args.max_minutes,
    )

    records = build_mixed_records(
        data_manifest=args.data_manifest,
        real_manifest=args.real_manifest,
        synthetic_manifest=args.synthetic_manifest,
        real_ratio=args.real_ratio,
        seed=train_cfg.seed,
    )

    val_records = _load_records(args.val_manifest) if args.val_manifest else None

    train_sft(
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        records=records,
        tokenizer=tokenizer,
        output_dir=args.output_dir,
        device_arg=args.device,
        resume=args.resume,
        val_records=val_records,
        eval_every=args.eval_every,
        early_stop_patience=args.early_stop_patience,
    )


if __name__ == "__main__":
    main()
