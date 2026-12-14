from __future__ import annotations

import math
from typing import Any, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from distill.config import ModelConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed * self.weight


class RotaryEmbedding(nn.Module):
    """Precomputed RoPE cos/sin cache with dynamic extension."""

    def __init__(self, head_dim: int, max_seq_len: int = 2048, theta: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, seq_len: int, offset: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        needed = offset + seq_len
        if needed > self.cos_cached.shape[0]:
            self._build_cache(max(needed, self.cos_cached.shape[0] * 2))
        return (
            self.cos_cached[offset : offset + seq_len],
            self.sin_cached[offset : offset + seq_len],
        )


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # q, k: [B, H, T, D]; cos, sin: [T, D]
    cos_u = cos.unsqueeze(0).unsqueeze(0).to(dtype=q.dtype)
    sin_u = sin.unsqueeze(0).unsqueeze(0).to(dtype=q.dtype)
    q_rot = (q * cos_u) + (_rotate_half(q) * sin_u)
    k_rot = (k * cos_u) + (_rotate_half(k) * sin_u)
    return q_rot, k_rot


class GroupedQueryAttention(nn.Module):
    """Causal Grouped-Query Attention with optional KV-cache for streaming inference."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        max_seq_len: int = 2048,
        rope_theta: float = 10000.0,
        use_rope: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        assert n_heads % n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads
        self.head_dim = d_model // n_heads
        self.use_rope = use_rope
        self.dropout = float(dropout)

        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=False)
        self.attn_drop = nn.Dropout(self.dropout)

        self.rope = RotaryEmbedding(self.head_dim, max_seq_len=max_seq_len, theta=rope_theta) if use_rope else None

    def forward(
        self,
        x: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        offset = past_kv[0].shape[2] if past_kv is not None else 0
        if self.rope is not None:
            cos, sin = self.rope(seq_len, offset=offset)
            q, k = _apply_rope(q, k, cos, sin)

        if past_kv is not None:
            k = torch.cat((past_kv[0], k), dim=2)
            v = torch.cat((past_kv[1], v), dim=2)
        present_kv = (k, v)

        if self.n_rep > 1:
            k_exp = k.repeat_interleave(self.n_rep, dim=1)
            v_exp = v.repeat_interleave(self.n_rep, dim=1)
        else:
            k_exp, v_exp = k, v

        total_len = k_exp.shape[2]
        drop_p = self.dropout if self.training else 0.0
        if attn_mask is not None:
            # Explicit additive or boolean mask [B, 1, seq_len, total_len]
            scores = torch.matmul(q, k_exp.transpose(-2, -1)) / math.sqrt(self.head_dim)
            scores = scores + attn_mask
            probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
            probs = self.attn_drop(probs)
            out = torch.matmul(probs, v_exp)
        elif seq_len > 1 and offset > 0:
            # Crucial for KV-cache prefill when text/prefix chunk follows cached voice_state:
            # query position i (at absolute position offset + i) can attend to keys 0 .. offset + i.
            causal_mask = torch.triu(
                torch.full((seq_len, total_len), float("-inf"), device=q.device, dtype=q.dtype),
                diagonal=offset + 1,
            )
            out = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=causal_mask, dropout_p=drop_p)
        else:
            is_causal = seq_len > 1 and offset == 0
            out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=is_causal, dropout_p=drop_p)

        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        return self.o_proj(out), present_kv


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        d_ff: int,
        max_seq_len: int = 2048,
        rope_theta: float = 10000.0,
        use_rope: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(d_model)
        self.attn = GroupedQueryAttention(
            d_model=d_model,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            max_seq_len=max_seq_len,
            rope_theta=rope_theta,
            use_rope=use_rope,
            dropout=dropout,
        )
        self.ffn_norm = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)
        self.resid_drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        attn_out, present_kv = self.attn(self.attn_norm(x), past_kv=past_kv, attn_mask=attn_mask)
        x = x + self.resid_drop(attn_out)
        x = x + self.resid_drop(self.ffn(self.ffn_norm(x)))
        return x, present_kv


class LocalMTPHead(nn.Module):
    """Local Multi-Token Prediction Transformer predicting codebooks 1..K-1 from h_t & cb0..cb{K-2}."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.proj_in = nn.Linear(cfg.d_model, cfg.mtp_d_model, bias=False)
        self.cb_embeds = nn.ModuleList(
            [nn.Embedding(cfg.audio_vocab_size, cfg.mtp_d_model) for _ in range(cfg.num_codebooks - 1)]
        )
        self.slot_embed = nn.Parameter(torch.randn(1, cfg.num_codebooks, cfg.mtp_d_model) * 0.02)
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=cfg.mtp_d_model,
                    n_heads=cfg.mtp_n_heads,
                    n_kv_heads=cfg.mtp_n_heads,
                    d_ff=cfg.mtp_d_ff,
                    max_seq_len=cfg.num_codebooks + 2,
                    use_rope=False,
                    dropout=cfg.dropout,
                )
                for _ in range(cfg.mtp_n_layers)
            ]
        )
        self.in_drop = nn.Dropout(cfg.dropout)
        self.norm = RMSNorm(cfg.mtp_d_model)
        self.out_heads = nn.ModuleList(
            [nn.Linear(cfg.mtp_d_model, cfg.codebook_size, bias=False) for _ in range(cfg.num_codebooks - 1)]
        )

    def forward_parallel(self, h_t: torch.Tensor, prev_codes: torch.Tensor) -> torch.Tensor:
        """
        Training forward pass across valid audio positions.
        h_t: [N, d_model]
        prev_codes: [N, K-1] containing codebooks 0..K-2
        Returns logits: [N, K-1, codebook_size] predicting codebooks 1..K-1.
        """
        n_pos = h_t.shape[0]
        seq_tokens = [self.proj_in(h_t)]
        for k in range(self.cfg.num_codebooks - 1):
            seq_tokens.append(self.cb_embeds[k](prev_codes[:, k]))
        # [N, K, mtp_d_model] with explicit learnable codebook slot embeddings
        x = self.in_drop(torch.stack(seq_tokens, dim=1) + self.slot_embed)
        for layer in self.layers:
            x, _ = layer(x)
        x = self.norm(x)
        # Position k in 0..K-2 predicts codebook k+1
        logits = [self.out_heads[k](x[:, k + 1, :]) for k in range(self.cfg.num_codebooks - 1)]
        return torch.stack(logits, dim=1) if n_pos > 0 else torch.empty(
            (0, self.cfg.num_codebooks - 1, self.cfg.codebook_size), device=h_t.device
        )

    @torch.no_grad()
    def sample_frame(
        self,
        h_t: torch.Tensor,
        cb0_token: torch.Tensor,
        temperature: float = 0.30,
        top_k: int = 16,
    ) -> list[int]:
        """Sequentially sample codebooks 1..K-1 for a single frame using KV-cache."""
        # Start sequence with [proj(h_t) + slot[0], emb_0(cb0) + slot[1], ...]
        h_tok = self.proj_in(h_t).unsqueeze(1) + self.slot_embed[:, 0:1, :]  # [1, 1, mtp_d_model]
        past_kvs: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(self.layers)

        x = h_tok
        for idx, layer in enumerate(self.layers):
            x, past_kvs[idx] = layer(x, past_kv=past_kvs[idx])

        prev_tok = cb0_token.view(1)
        sampled: list[int] = [int(prev_tok.item())]

        for k in range(self.cfg.num_codebooks - 1):
            step_x = self.cb_embeds[k](prev_tok).unsqueeze(1) + self.slot_embed[:, k + 1 : k + 2, :]
            for idx, layer in enumerate(self.layers):
                step_x, past_kvs[idx] = layer(step_x, past_kv=past_kvs[idx])
            logits = self.out_heads[k](self.norm(step_x[:, 0, :]))
            next_tok = _sample_from_logits(logits[0], temperature=temperature, top_k=top_k)
            sampled.append(int(next_tok.item()))
            prev_tok = next_tok.view(1)

        return sampled


def _sample_from_logits(logits: torch.Tensor, temperature: float = 0.8, top_k: int = 50) -> torch.Tensor:
    if temperature <= 0.0:
        return torch.argmax(logits, dim=-1)
    scaled = logits.float() / temperature
    if top_k > 0 and top_k < scaled.shape[-1]:
        vals, _ = torch.topk(scaled, top_k)
        cutoff = vals[-1]
        scaled = torch.where(scaled < cutoff, torch.full_like(scaled, float("-inf")), scaled)
    probs = F.softmax(scaled, dim=-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


class OmniMTPModel(nn.Module):
    """Omni-MTP-VIEN-55M: Causal Temporal Transformer (cb0) + Local MTP Head (cb1..7)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.gradient_checkpointing = False

        self.text_embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.audio_embeds = nn.ModuleList(
            [nn.Embedding(cfg.audio_vocab_size, cfg.d_model) for _ in range(cfg.num_codebooks)]
        )
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=cfg.d_model,
                    n_heads=cfg.n_heads,
                    n_kv_heads=cfg.n_kv_heads,
                    d_ff=cfg.d_ff,
                    max_seq_len=cfg.max_seq_len,
                    rope_theta=cfg.rope_theta,
                    use_rope=True,
                    dropout=cfg.dropout,
                )
                for _ in range(cfg.n_layers)
            ]
        )
        self.emb_drop = nn.Dropout(cfg.dropout)
        self.norm = RMSNorm(cfg.d_model)
        self.cb0_head = nn.Linear(cfg.d_model, cfg.audio_vocab_size, bias=False)
        self.mtp_head = LocalMTPHead(cfg)
        self._init_weights()

    def _init_weights(self) -> None:
        """Standard GPT/LLaMA initialization so embedding variance matches transformer depth."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

        backbone_resid_std = 0.02 / math.sqrt(2.0 * max(1, self.cfg.n_layers))
        for layer in self.layers:
            nn.init.normal_(layer.attn.o_proj.weight, mean=0.0, std=backbone_resid_std)
            nn.init.normal_(layer.ffn.down_proj.weight, mean=0.0, std=backbone_resid_std)

        mtp_resid_std = 0.02 / math.sqrt(2.0 * max(1, self.cfg.mtp_n_layers))
        for layer in self.mtp_head.layers:
            nn.init.normal_(layer.attn.o_proj.weight, mean=0.0, std=mtp_resid_std)
            nn.init.normal_(layer.ffn.down_proj.weight, mean=0.0, std=mtp_resid_std)

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        self.gradient_checkpointing = enabled

    def embed_audio_frames(self, audio_codes: torch.Tensor) -> torch.Tensor:
        """Sum embeddings across K codebooks and scale by 1/sqrt(K) to match text embedding variance."""
        emb = self.audio_embeds[0](audio_codes[..., 0])
        for k in range(1, self.cfg.num_codebooks):
            emb = emb + self.audio_embeds[k](audio_codes[..., k])
        return emb * (1.0 / math.sqrt(float(self.cfg.num_codebooks)))

    def _run_backbone(
        self,
        inputs_embeds: torch.Tensor,
        past_kvs: list[tuple[torch.Tensor, torch.Tensor] | None] | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        x = self.emb_drop(inputs_embeds)
        new_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx, layer in enumerate(self.layers):
            past = past_kvs[idx] if past_kvs is not None else None
            if self.gradient_checkpointing and self.training and past is None:
                def _fn(inp: torch.Tensor, blk: TransformerBlock = layer) -> torch.Tensor:
                    out, _ = blk(inp, past_kv=None, attn_mask=attn_mask)
                    return out

                x = torch_checkpoint(_fn, x, use_reentrant=False)
                new_kvs.append((torch.empty(0), torch.empty(0)))
            else:
                x, kv = layer(x, past_kv=past, attn_mask=attn_mask)
                new_kvs.append(kv)
        return self.norm(x), new_kvs

    def compute_loss(
        self,
        text_ids: torch.Tensor,
        ref_audio_codes: torch.Tensor,
        target_audio_codes: torch.Tensor,
        text_lens: torch.Tensor,
        ref_lens: torch.Tensor,
        target_lens: torch.Tensor,
        ref_text_ids: torch.Tensor | None = None,
        ref_text_lens: torch.Tensor | None = None,
        target_truncated: torch.Tensor | None = None,
        cb0_weight: float = 1.0,
        mtp_weight: float = 0.7,
        label_smoothing: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        """
        Compute teacher-forced Cross-Entropy on 1-shot in-context layout:
        [ref_text | REF_AUDIO_BOS | ref_audio | target_text | BOS_frame | target_audio | EOS].
        Uses decayed per-codebook weights (emphasizing cb0..cb2) and skips EOS on truncated targets.
        """
        device = text_ids.device
        bsz = text_ids.shape[0]
        ref_bos_frame = torch.full(
            (1, self.cfg.num_codebooks), self.cfg.audio_ref_bos_id, dtype=torch.long, device=device
        )
        bos_frame = torch.full(
            (1, self.cfg.num_codebooks), self.cfg.audio_bos_id, dtype=torch.long, device=device
        )
        eos_frame = torch.full(
            (1, self.cfg.num_codebooks), self.cfg.audio_eos_id, dtype=torch.long, device=device
        )

        # Build packed sequences per sample and pad to batch max length
        seq_embeds: list[torch.Tensor] = []
        seq_lens: list[int] = []
        target_positions: list[tuple[int, int, int, bool]] = []  # (batch_idx, pred_start, tg_len, include_eos)

        for i in range(bsz):
            r_len = int(ref_lens[i].item())
            rt_len = int(ref_text_lens[i].item()) if (ref_text_ids is not None and ref_text_lens is not None) else 0
            tx_len = int(text_lens[i].item())
            tg_len = int(target_lens[i].item())
            include_eos = not (bool(target_truncated[i].item()) if target_truncated is not None else False)

            parts: list[torch.Tensor] = []
            prefix_len = 0
            if r_len > 0:
                if rt_len > 0 and ref_text_ids is not None:
                    parts.append(self.text_embed(ref_text_ids[i, :rt_len]))
                    prefix_len += rt_len
                parts.append(self.embed_audio_frames(ref_bos_frame.unsqueeze(0))[0])
                parts.append(self.embed_audio_frames(ref_audio_codes[i : i + 1, :r_len, :])[0])
                prefix_len += 1 + r_len

            parts.append(self.text_embed(text_ids[i, :tx_len]))
            parts.append(self.embed_audio_frames(bos_frame.unsqueeze(0))[0])

            pred_start = prefix_len + tx_len  # position of BOS_frame predicting target frame 0
            parts.append(self.embed_audio_frames(target_audio_codes[i : i + 1, :tg_len, :])[0])

            full_emb = torch.cat(parts, dim=0)
            if full_emb.shape[0] > self.cfg.max_seq_len:
                full_emb = full_emb[: self.cfg.max_seq_len]
                tg_len = max(1, full_emb.shape[0] - pred_start - 1)
                include_eos = False  # Never teach fake mid-sentence EOS on truncated target

            seq_embeds.append(full_emb)
            seq_lens.append(full_emb.shape[0])
            target_positions.append((i, pred_start, tg_len, include_eos))

        max_len = max(seq_lens)
        padded_embeds = torch.zeros((bsz, max_len, self.cfg.d_model), device=device, dtype=seq_embeds[0].dtype)
        # Causal + key padding additive mask [B, 1, max_len, max_len]
        causal = torch.triu(torch.full((max_len, max_len), float("-inf"), device=device), diagonal=1)
        attn_mask = causal.unsqueeze(0).unsqueeze(0).expand(bsz, 1, max_len, max_len).clone()

        for i, emb in enumerate(seq_embeds):
            s_len = emb.shape[0]
            padded_embeds[i, :s_len, :] = emb
            if s_len < max_len:
                attn_mask[i, :, :, s_len:] = float("-inf")

        hidden, _ = self._run_backbone(padded_embeds, attn_mask=attn_mask)

        # Gather hidden states predicting [target frames 0..tg_len-1 (+ optional EOS)]
        cb0_hidden_list: list[torch.Tensor] = []
        cb0_labels_list: list[torch.Tensor] = []
        mtp_hidden_list: list[torch.Tensor] = []
        mtp_codes_list: list[torch.Tensor] = []

        for i, pred_start, tg_len, include_eos in target_positions:
            n_targets = tg_len + (1 if include_eos else 0)
            n_pred = min(n_targets, max_len - pred_start)
            if n_pred <= 0:
                continue
            h_slice = hidden[i, pred_start : pred_start + n_pred, :]
            tgt_slice = target_audio_codes[i, :tg_len, :]
            full_tgt = torch.cat((tgt_slice, eos_frame), dim=0)[:n_pred] if include_eos else tgt_slice[:n_pred]

            cb0_hidden_list.append(h_slice)
            cb0_labels_list.append(full_tgt[:, 0])

            # MTP only supervises actual acoustic frames (exclude EOS frame)
            n_acoustic = min(tg_len, n_pred)
            if n_acoustic > 0:
                mtp_hidden_list.append(h_slice[:n_acoustic])
                mtp_codes_list.append(full_tgt[:n_acoustic])

        all_h_cb0 = torch.cat(cb0_hidden_list, dim=0)
        all_lbl_cb0 = torch.cat(cb0_labels_list, dim=0)
        cb0_logits = self.cb0_head(all_h_cb0)
        loss_cb0 = F.cross_entropy(cb0_logits, all_lbl_cb0, label_smoothing=label_smoothing)

        if mtp_hidden_list:
            all_h_mtp = torch.cat(mtp_hidden_list, dim=0)
            all_codes_mtp = torch.cat(mtp_codes_list, dim=0)
            mtp_logits = self.mtp_head.forward_parallel(all_h_mtp, all_codes_mtp[:, :-1])  # [N, K-1, V]
            mtp_targets = all_codes_mtp[:, 1:]  # [N, K-1]

            # Per-codebook decayed weighting (e.g. [8, 6, 6, 4, 4, 2, 2] for cb1..cb7)
            raw_w = list(self.cfg.codebook_weights[1 : self.cfg.num_codebooks])
            if len(raw_w) != self.cfg.num_codebooks - 1:
                raw_w = [1.0] * (self.cfg.num_codebooks - 1)
            w_sum = max(1e-8, float(sum(raw_w)))

            per_cb_losses: list[torch.Tensor] = []
            loss_mtp = torch.zeros((), device=device, dtype=loss_cb0.dtype)
            for k_idx in range(self.cfg.num_codebooks - 1):
                lk = F.cross_entropy(
                    mtp_logits[:, k_idx, :],
                    mtp_targets[:, k_idx],
                    label_smoothing=label_smoothing,
                )
                per_cb_losses.append(lk.detach())
                loss_mtp = loss_mtp + (raw_w[k_idx] / w_sum) * lk

            loss_cb12 = torch.stack(per_cb_losses[: min(2, len(per_cb_losses))]).mean()
            loss_cb37 = (
                torch.stack(per_cb_losses[2:]).mean() if len(per_cb_losses) > 2 else loss_cb12
            )
        else:
            loss_mtp = torch.zeros((), device=device, dtype=loss_cb0.dtype)
            loss_cb12 = torch.zeros((), device=device, dtype=loss_cb0.dtype)
            loss_cb37 = torch.zeros((), device=device, dtype=loss_cb0.dtype)

        total_loss = (cb0_weight * loss_cb0) + (mtp_weight * loss_mtp)
        return {
            "loss": total_loss,
            "loss_cb0": loss_cb0.detach(),
            "loss_mtp": loss_mtp.detach(),
            "loss_cb12": loss_cb12.detach(),
            "loss_cb37": loss_cb37.detach(),
        }

    @torch.no_grad()
    def prefill_voice_state(
        self,
        ref_audio_codes: torch.Tensor,
        ref_text_ids: torch.Tensor | None = None,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Prefill KV-cache with [ref_text (optional) | REF_AUDIO_BOS | ref_audio] for Warm TTFA."""
        if ref_audio_codes.dim() == 2:
            ref_audio_codes = ref_audio_codes.unsqueeze(0)
        device = ref_audio_codes.device
        ref_bos = torch.full(
            (1, 1, self.cfg.num_codebooks), self.cfg.audio_ref_bos_id, dtype=torch.long, device=device
        )
        parts: list[torch.Tensor] = []
        if ref_text_ids is not None and ref_text_ids.numel() > 0:
            if ref_text_ids.dim() == 1:
                ref_text_ids = ref_text_ids.unsqueeze(0)
            parts.append(self.text_embed(ref_text_ids.to(device)))
        parts.append(self.embed_audio_frames(ref_bos))
        parts.append(self.embed_audio_frames(ref_audio_codes))
        ref_emb = torch.cat(parts, dim=1)
        _, kvs = self._run_backbone(ref_emb, past_kvs=None)
        return kvs

    @torch.no_grad()
    def generate_stream(
        self,
        text_ids: torch.Tensor,
        ref_audio_codes: torch.Tensor | None = None,
        ref_text_ids: torch.Tensor | None = None,
        voice_state: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        max_frames: int = 250,
        temperature: float = 0.65,
        top_k: int = 40,
        mtp_temperature: float = 0.30,
        mtp_top_k: int = 16,
        repetition_penalty: float = 1.15,
        repetition_window: int = 16,
    ) -> Iterator[list[int]]:
        """Stream RVQ frames [K] incrementally at 12.5 Hz using KV-cache and dual-temperature sampling."""
        self.eval()
        if text_ids.dim() == 1:
            text_ids = text_ids.unsqueeze(0)
        device = text_ids.device

        past_kvs = voice_state
        if past_kvs is None and ref_audio_codes is not None and ref_audio_codes.numel() > 0:
            past_kvs = self.prefill_voice_state(ref_audio_codes, ref_text_ids=ref_text_ids)

        # Prefill target text + BOS audio frame
        bos_frame = torch.full(
            (1, 1, self.cfg.num_codebooks), self.cfg.audio_bos_id, dtype=torch.long, device=device
        )
        prefix_emb = torch.cat(
            (self.text_embed(text_ids), self.embed_audio_frames(bos_frame)),
            dim=1,
        )
        hidden, past_kvs = self._run_backbone(prefix_emb, past_kvs=past_kvs)
        h_last = hidden[:, -1, :]

        recent_cb0: list[int] = []
        for _ in range(max_frames):
            cb0_logits = self.cb0_head(h_last)[0].clone()
            # Restrict sampling away from PAD/BOS/REF_BOS; allow real codes 0..codebook_size-1 and EOS
            cb0_logits[self.cfg.audio_pad_id] = float("-inf")
            cb0_logits[self.cfg.audio_bos_id] = float("-inf")
            if self.cfg.audio_ref_bos_id < cb0_logits.shape[-1]:
                cb0_logits[self.cfg.audio_ref_bos_id] = float("-inf")

            if repetition_penalty > 1.0 and recent_cb0:
                for tok_id in set(recent_cb0[-repetition_window:]):
                    if cb0_logits[tok_id] > 0:
                        cb0_logits[tok_id] = cb0_logits[tok_id] / repetition_penalty
                    else:
                        cb0_logits[tok_id] = cb0_logits[tok_id] * repetition_penalty

            cb0_tok = _sample_from_logits(cb0_logits, temperature=temperature, top_k=top_k)
            cb0_id = int(cb0_tok.item())
            if cb0_id == self.cfg.audio_eos_id:
                break
            recent_cb0.append(cb0_id)

            frame_tokens = self.mtp_head.sample_frame(
                h_t=h_last,
                cb0_token=cb0_tok,
                temperature=mtp_temperature,
                top_k=mtp_top_k,
            )
            yield frame_tokens

            frame_tensor = torch.tensor(frame_tokens, dtype=torch.long, device=device).view(1, 1, -1)
            next_emb = self.embed_audio_frames(frame_tensor)
            hidden, past_kvs = self._run_backbone(next_emb, past_kvs=past_kvs)
            h_last = hidden[:, -1, :]

    def count_parameters(self) -> dict[str, int]:
        text_embed_p = sum(p.numel() for p in self.text_embed.parameters())
        audio_embed_p = sum(p.numel() for p in self.audio_embeds.parameters())
        backbone_p = (
            sum(p.numel() for p in self.layers.parameters())
            + sum(p.numel() for p in self.norm.parameters())
            + sum(p.numel() for p in self.cb0_head.parameters())
        )
        mtp_p = sum(p.numel() for p in self.mtp_head.parameters())
        total = sum(p.numel() for p in self.parameters())
        return {
            "text_embed": text_embed_p,
            "audio_embed": audio_embed_p,
            "backbone": backbone_p,
            "mtp_head": mtp_p,
            "total": total,
        }
