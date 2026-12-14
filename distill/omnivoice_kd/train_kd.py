from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


def select_layer_indices(teacher_layers: int, student_layers: int) -> list[int]:
    """Select evenly-spaced layer indices always preserving layer 0 and the final layer."""
    if student_layers <= 0 or student_layers > teacher_layers:
        raise ValueError(f"student_layers ({student_layers}) must be in [1, {teacher_layers}].")
    if student_layers == teacher_layers:
        return list(range(teacher_layers))
    if student_layers == 1:
        return [0]
    raw = np.linspace(0, teacher_layers - 1, num=student_layers)
    indices = [int(round(x)) for x in raw]
    # Guarantee strict uniqueness and sorted order
    dedup: list[int] = []
    for idx in indices:
        if not dedup or idx > dedup[-1]:
            dedup.append(idx)
        else:
            dedup.append(min(teacher_layers - 1, dedup[-1] + 1))
    dedup[0] = 0
    dedup[-1] = teacher_layers - 1
    assert len(set(dedup)) == student_layers, f"Failed to select {student_layers} unique layers from {teacher_layers}"
    return dedup


def compute_weighted_kd_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    codebook_weights: list[float],
    temperature: float = 1.5,
) -> torch.Tensor:
    """
    Memory-efficient per-codebook weighted KL divergence on masked audio positions (labels != -100).
    student_logits / teacher_logits: [B, C, S, V]
    labels: [B, C, S]
    """
    num_cb = student_logits.shape[1]
    if len(codebook_weights) != num_cb:
        raise ValueError(f"Expected {num_cb} codebook weights, got {len(codebook_weights)}")

    w_sum = float(sum(codebook_weights))
    norm_weights = [float(w) / max(w_sum, 1e-8) for w in codebook_weights]
    temp = max(1e-4, float(temperature))

    total_kd = student_logits.new_zeros((), dtype=torch.float32)
    any_valid = False
    for c in range(num_cb):
        valid_c = labels[:, c] != -100
        if not bool(valid_c.any()):
            continue
        any_valid = True
        s_c = student_logits[:, c][valid_c].float() / temp
        t_c = teacher_logits[:, c][valid_c].float().detach() / temp
        kl_c = F.kl_div(
            F.log_softmax(s_c, dim=-1),
            F.softmax(t_c, dim=-1),
            reduction="batchmean",
        ) * (temp * temp)
        total_kd = total_kd + (norm_weights[c] * kl_c)

    return total_kd if any_valid else student_logits.sum() * 0.0


def _load_shard_records(paths: list[Path]) -> list[dict[str, Any]]:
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
    if raw.exists():
        return raw
    manifest_dir = rec.get("_manifest_dir")
    if manifest_dir:
        cand = Path(manifest_dir) / raw
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Could not locate Higgs shard '{raw}' (manifest_dir={manifest_dir}).")


class HiggsOmniVoiceDataset(Dataset):
    """Feeds Higgs [8, T] .npz shards into OmniVoice's native OmniVoiceSampleProcessor."""

    def __init__(self, records: list[dict[str, Any]], processor: Any, max_frames: int = 400) -> None:
        self.records = records
        self.processor = processor
        self.max_frames = max_frames

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        npz_path = _resolve_codes_path(rec)
        with np.load(npz_path) as data:
            arr = data["codes"]  # [8, T]
        audio_tokens = torch.from_numpy(arr[:, : self.max_frames].copy()).long()
        lang_raw = str(rec.get("lang", "vi")).lower()
        lang_id = "en" if lang_raw == "en" else "vi"
        sample = {
            "audio_tokens": audio_tokens,
            "label": {
                "text": str(rec["text"]),
                "language_id": lang_id,
                "instruct": str(rec.get("voice_design", "None") or "None"),
            },
        }
        return self.processor(sample)


def build_pruned_student(
    teacher: Any,
    num_layers: int,
    attn_implementation: str = "sdpa",
    freeze_text_embed: bool = True,
) -> tuple[Any, list[int]]:
    from omnivoice.models.omnivoice import OmniVoice

    teacher_layers = int(teacher.config.llm_config.num_hidden_layers)
    layer_indices = select_layer_indices(teacher_layers, num_layers)

    student_cfg = copy.deepcopy(teacher.config)
    student_cfg.llm_config.num_hidden_layers = num_layers
    if hasattr(student_cfg.llm_config, "max_window_layers"):
        student_cfg.llm_config.max_window_layers = num_layers
    if getattr(student_cfg.llm_config, "layer_types", None) is not None:
        student_cfg.llm_config.layer_types = ["full_attention"] * num_layers
    student_cfg.llm_config._attn_implementation = attn_implementation
    student_cfg.dtype = "float32"
    student_cfg.llm_config.dtype = "float32"

    student = OmniVoice(student_cfg)
    # Initialize directly from pretrained Teacher weights (cast to FP32 for stable AMP master weights)
    student.llm.embed_tokens.load_state_dict(
        {k: v.float() for k, v in teacher.llm.embed_tokens.state_dict().items()}
    )
    student.llm.norm.load_state_dict({k: v.float() for k, v in teacher.llm.norm.state_dict().items()})
    student.audio_embeddings.load_state_dict(
        {k: v.float() for k, v in teacher.audio_embeddings.state_dict().items()}
    )
    student.audio_heads.load_state_dict({k: v.float() for k, v in teacher.audio_heads.state_dict().items()})
    for dst_i, src_i in enumerate(layer_indices):
        student.llm.layers[dst_i].load_state_dict(
            {k: v.float() for k, v in teacher.llm.layers[src_i].state_dict().items()}
        )

    if freeze_text_embed:
        for p in student.llm.embed_tokens.parameters():
            p.requires_grad = False

    return student, layer_indices


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def _save_hf_student(
    target_dir: Path,
    student: Any,
    tokenizer: Any,
    extra_meta: dict[str, Any] | None = None,
) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    student.save_pretrained(str(target_dir))
    tokenizer.save_pretrained(str(target_dir))
    if extra_meta:
        (target_dir / "distill_meta.json").write_text(
            json.dumps(extra_meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    return target_dir


def _save_resume_bundle(
    output_dir: Path,
    student: Any,
    tokenizer: Any,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    step: int,
    best_val_loss: float,
    no_improve_evals: int,
    layer_indices: list[int],
    teacher_id: str,
) -> Path:
    latest_dir = _save_hf_student(
        output_dir / "latest_student",
        student,
        tokenizer,
        extra_meta={
            "teacher_id": teacher_id,
            "layer_indices": layer_indices,
            "step": step,
            "best_val_loss": best_val_loss,
        },
    )
    torch.save(
        {
            "step": step,
            "best_val_loss": best_val_loss,
            "no_improve_evals": no_improve_evals,
            "layer_indices": layer_indices,
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
        },
        output_dir / "trainer_state.pt",
    )
    return latest_dir


@torch.no_grad()
def _evaluate_kd(
    student: Any,
    teacher: Any,
    val_loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    codebook_weights: list[float],
    kd_alpha: float,
    kd_temp: float,
    max_batches: int = 50,
) -> dict[str, float]:
    student.eval()
    sum_total, sum_ce, sum_kd = 0.0, 0.0, 0.0
    n = 0
    for batch in val_loader:
        if n >= max_batches:
            break
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        audio_mask = batch["audio_mask"].to(device, non_blocking=True)
        position_ids = batch["position_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            t_out = teacher(
                input_ids=input_ids,
                audio_mask=audio_mask,
                attention_mask=attention_mask,
                position_ids=position_ids,
            )
            s_out = student(
                input_ids=input_ids,
                audio_mask=audio_mask,
                labels=labels,
                attention_mask=attention_mask,
                position_ids=position_ids,
            )
        loss_ce = s_out.loss.float()
        loss_kd = compute_weighted_kd_loss(
            student_logits=s_out.logits,
            teacher_logits=t_out.logits,
            labels=labels,
            codebook_weights=codebook_weights,
            temperature=kd_temp,
        )
        loss = (kd_alpha * loss_kd) + ((1.0 - kd_alpha) * loss_ce)
        sum_total += float(loss.item())
        sum_ce += float(loss_ce.item())
        sum_kd += float(loss_kd.item())
        n += 1

    student.train()
    denom = float(max(1, n))
    return {"val_loss": sum_total / denom, "val_ce": sum_ce / denom, "val_kd": sum_kd / denom}


def train_kd(args: argparse.Namespace) -> Path:
    from omnivoice.data.collator import PaddingDataCollator
    from omnivoice.data.processor import OmniVoiceSampleProcessor
    from omnivoice.models.omnivoice import OmniVoice
    from transformers import AutoTokenizer

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested --device cuda, but CUDA is not available.")
    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else (args.device if args.device != "auto" else "cpu")
    )
    use_amp = device.type == "cuda" and args.precision == "fp16"

    print(f"[KD] Loading frozen Teacher '{args.teacher_id}' on {device}...", flush=True)
    teacher_dtype = torch.float16 if device.type == "cuda" else torch.float32
    teacher = (
        OmniVoice.from_pretrained(
            args.teacher_id,
            train=True,
            attn_implementation="sdpa",
            dtype=teacher_dtype,
        )
        .to(device)
        .eval()
    )
    for p in teacher.parameters():
        p.requires_grad = False

    tokenizer = AutoTokenizer.from_pretrained(args.teacher_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    latest_dir = output_dir / "latest_student"
    state_file = output_dir / "trainer_state.pt"

    resumed = False
    start_step = 0
    best_val_loss = float("inf")
    no_improve_evals = 0
    layer_indices: list[int] = select_layer_indices(
        int(teacher.config.llm_config.num_hidden_layers), args.student_layers
    )

    if args.resume == "auto" and latest_dir.exists() and (latest_dir / "config.json").exists():
        print(f"[KD] Resuming Student weights from {latest_dir}...", flush=True)
        student = (
            OmniVoice.from_pretrained(
                str(latest_dir),
                train=True,
                attn_implementation="sdpa",
                dtype=torch.float32,
            )
            .to(device)
        )
        if args.freeze_text_embed:
            for p in student.llm.embed_tokens.parameters():
                p.requires_grad = False
        resumed = True
    else:
        print(
            f"[KD] Building pruned {args.student_layers}L Student from Teacher "
            f"({teacher.config.llm_config.num_hidden_layers}L -> layers {layer_indices})...",
            flush=True,
        )
        student, layer_indices = build_pruned_student(
            teacher=teacher,
            num_layers=args.student_layers,
            attn_implementation="sdpa",
            freeze_text_embed=args.freeze_text_embed,
        )
        student = student.to(device)

    if device.type == "cuda" and not args.no_grad_ckpt:
        student.llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    total_p = sum(p.numel() for p in student.parameters())
    train_p = sum(p.numel() for p in student.parameters() if p.requires_grad)
    print(
        f"[KD] Student params: total={total_p / 1e6:.2f}M | trainable={train_p / 1e6:.2f}M "
        f"(freeze_text_embed={args.freeze_text_embed})",
        flush=True,
    )

    trainable_params = [p for p in student.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if resumed and state_file.exists():
        st = torch.load(state_file, map_location=device, weights_only=False)
        optimizer.load_state_dict(st["optimizer"])
        scaler.load_state_dict(st["scaler"])
        start_step = int(st.get("step", 0))
        best_val_loss = float(st.get("best_val_loss", float("inf")))
        no_improve_evals = int(st.get("no_improve_evals", 0))
        layer_indices = list(st.get("layer_indices", layer_indices))
        print(f"[KD] Restored trainer_state at step={start_step}, best_val_loss={best_val_loss:.4f}", flush=True)

    train_records = _load_shard_records(args.train_manifest)
    val_records = _load_shard_records(args.val_manifest) if args.val_manifest else []
    print(f"[KD] Loaded shards: train={len(train_records)}, val={len(val_records)}", flush=True)

    processor = OmniVoiceSampleProcessor(
        text_tokenizer=tokenizer,
        num_channels=int(teacher.config.num_audio_codebook),
        audio_mask_id=int(teacher.config.audio_mask_id),
        prompt_ratio_range=(0.0, 0.3),
        mask_ratio_range=(0.0, 1.0),
        drop_cond_ratio=0.1,
        language_ratio=0.8,
        use_pinyin_ratio=0.0,
        instruct_ratio=0.0,
        only_instruct_ratio=0.0,
    )
    collator = PaddingDataCollator(processor=processor, batch_tokens=4096)

    train_ds = HiggsOmniVoiceDataset(train_records, processor=processor, max_frames=args.max_frames)
    # Keep num_workers=0 to avoid Rust HuggingFace tokenizers fork deadlocks on Linux/Kaggle
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        collate_fn=collator,
    )
    val_loader = (
        DataLoader(
            HiggsOmniVoiceDataset(val_records, processor=processor, max_frames=args.max_frames),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=collator,
        )
        if val_records
        else None
    )

    codebook_weights = list(teacher.config.audio_codebook_weights)
    student.train()
    step = start_step
    micro_step = 0
    acc_loss, acc_ce, acc_kd = 0.0, 0.0, 0.0
    t_wall = time.monotonic()
    optimizer.zero_grad(set_to_none=True)

    while step < args.max_steps:
        for batch in train_loader:
            if step >= args.max_steps:
                break
            if args.max_minutes is not None and ((time.monotonic() - t_wall) / 60.0) >= args.max_minutes:
                saved = _save_resume_bundle(
                    output_dir, student, tokenizer, optimizer, scaler, step, best_val_loss, no_improve_evals, layer_indices, args.teacher_id
                )
                print(f"[KD] Reached --max-minutes ({args.max_minutes}m) at step {step}. Saved -> {saved}", flush=True)
                return saved

            input_ids = batch["input_ids"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            audio_mask = batch["audio_mask"].to(device, non_blocking=True)
            position_ids = batch["position_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                t_out = teacher(
                    input_ids=input_ids,
                    audio_mask=audio_mask,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                )

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                s_out = student(
                    input_ids=input_ids,
                    audio_mask=audio_mask,
                    labels=labels,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                )
                loss_ce = s_out.loss.float()
                loss_kd = compute_weighted_kd_loss(
                    student_logits=s_out.logits,
                    teacher_logits=t_out.logits,
                    labels=labels,
                    codebook_weights=codebook_weights,
                    temperature=args.kd_temp,
                )
                total_loss = (args.kd_alpha * loss_kd) + ((1.0 - args.kd_alpha) * loss_ce)
                scaled_loss = total_loss / float(args.grad_accum)

            scaler.scale(scaled_loss).backward()
            acc_loss += float(total_loss.item())
            acc_ce += float(loss_ce.item())
            acc_kd += float(loss_kd.item())
            micro_step += 1

            if micro_step % args.grad_accum == 0:
                lr_now = _cosine_lr(
                    step=step,
                    total_steps=args.max_steps,
                    warmup_steps=args.warmup_steps,
                    max_lr=args.lr,
                    min_lr=args.min_lr,
                )
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_now

                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

                step += 1
                if step % args.log_every == 0 or step == 1 or step == args.max_steps:
                    d = float(args.grad_accum)
                    elapsed = time.monotonic() - t_wall
                    print(
                        f"[KD] step={step}/{args.max_steps} loss={acc_loss / d:.4f} "
                        f"ce={acc_ce / d:.4f} kd={acc_kd / d:.4f} lr={lr_now:.2e} elapsed={elapsed:.0f}s",
                        flush=True,
                    )
                acc_loss = acc_ce = acc_kd = 0.0

                if step % args.save_every == 0:
                    _save_resume_bundle(
                        output_dir, student, tokenizer, optimizer, scaler, step, best_val_loss, no_improve_evals, layer_indices, args.teacher_id
                    )

                if val_loader is not None and args.eval_every > 0 and (step % args.eval_every == 0):
                    vm = _evaluate_kd(
                        student=student,
                        teacher=teacher,
                        val_loader=val_loader,
                        device=device,
                        use_amp=use_amp,
                        codebook_weights=codebook_weights,
                        kd_alpha=args.kd_alpha,
                        kd_temp=args.kd_temp,
                    )
                    vloss = vm["val_loss"]
                    if vloss < best_val_loss:
                        best_val_loss = vloss
                        no_improve_evals = 0
                        best_dir = _save_hf_student(
                            output_dir / "best_student",
                            student,
                            tokenizer,
                            extra_meta={
                                "teacher_id": args.teacher_id,
                                "layer_indices": layer_indices,
                                "step": step,
                                "best_val_loss": best_val_loss,
                                "val_ce": vm["val_ce"],
                                "val_kd": vm["val_kd"],
                            },
                        )
                        print(
                            f"[KD-VAL] step={step} val_loss={vloss:.4f} (NEW BEST -> {best_dir.name}) "
                            f"val_ce={vm['val_ce']:.4f} val_kd={vm['val_kd']:.4f}",
                            flush=True,
                        )
                    else:
                        no_improve_evals += 1
                        print(
                            f"[KD-VAL] step={step} val_loss={vloss:.4f} (best={best_val_loss:.4f}, "
                            f"no_improve={no_improve_evals}/{args.early_stop_patience or '-'}) "
                            f"val_ce={vm['val_ce']:.4f} val_kd={vm['val_kd']:.4f}",
                            flush=True,
                        )
                        if args.early_stop_patience > 0 and no_improve_evals >= args.early_stop_patience:
                            saved = _save_resume_bundle(
                                output_dir, student, tokenizer, optimizer, scaler, step, best_val_loss, no_improve_evals, layer_indices, args.teacher_id
                            )
                            print(f"[KD] Early stopping at step {step} (best_val_loss={best_val_loss:.4f}).", flush=True)
                            return saved

    saved = _save_resume_bundle(
        output_dir, student, tokenizer, optimizer, scaler, step, best_val_loss, no_improve_evals, layer_indices, args.teacher_id
    )
    if not (output_dir / "best_student" / "config.json").exists():
        _save_hf_student(
            output_dir / "best_student",
            student,
            tokenizer,
            extra_meta={"teacher_id": args.teacher_id, "layer_indices": layer_indices, "step": step},
        )
    print(f"[KD] Finished at step {step}. Saved -> {saved}", flush=True)
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Layer-Pruned Online Logit Knowledge Distillation from k2-fsa/OmniVoice (T4-ready)."
    )
    parser.add_argument("--teacher-id", type=str, default="k2-fsa/OmniVoice")
    parser.add_argument("--student-layers", type=int, default=10, help="Number of Qwen3 layers kept from 28L teacher.")
    parser.add_argument("--train-manifest", nargs="+", type=Path, required=True)
    parser.add_argument("--val-manifest", nargs="*", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/omnivoice_kd_10l"))
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--precision", type=str, default="fp16", choices=["fp16", "fp32"])
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--max-frames", type=int, default=400)
    parser.add_argument("--max-steps", type=int, default=6000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--warmup-steps", type=int, default=300)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--kd-alpha", type=float, default=0.7, help="Weight of KL logit distillation vs CE loss.")
    parser.add_argument("--kd-temp", type=float, default=1.5, help="Softmax temperature for logit distillation.")
    parser.add_argument("--freeze-text-embed", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--no-grad-ckpt", action="store_true")
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--early-stop-patience", type=int, default=8)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--max-minutes", type=float, default=360.0)
    parser.add_argument("--resume", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_kd(args)


if __name__ == "__main__":
    main()
