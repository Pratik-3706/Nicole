"""Text conditioning (Flan-T5 Q-Former + CLAP anchor) and continuous emotion trajectory planner."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from core.common import clap_text_features
from core.particles import N_WAVE_AXES


class _QFormerLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )

    def forward(self, q: torch.Tensor, kv: torch.Tensor, key_padding_mask: torch.Tensor | None = None):
        qn = self.norm1(q)
        q = q + self.self_attn(qn, qn, qn, need_weights=False)[0]
        q = q + self.cross_attn(self.norm2(q), kv, kv, key_padding_mask=key_padding_mask, need_weights=False)[0]
        q = q + self.ffn(self.norm3(q))
        return q


class MusicalIntentQFormer(nn.Module):
    """Compress token-level Flan-T5 states + global CLAP vector into compact conditioning slots."""

    def __init__(
        self,
        d_model: int,
        d_t5: int = 1024,
        clap_dim: int = 512,
        n_queries: int = 16,
        n_clap_slots: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.n_queries = n_queries
        self.n_clap_slots = n_clap_slots
        self.d_model = d_model

        self.t5_proj = nn.Linear(d_t5, d_model)
        self.queries = nn.Parameter(torch.randn(1, n_queries, d_model) * 0.02)
        self.layers = nn.ModuleList([_QFormerLayer(d_model, n_heads=min(8, max(1, d_model // 64)), dropout=dropout) for _ in range(2)])

        self.clap_proj = nn.Sequential(
            nn.Linear(clap_dim, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, n_clap_slots * d_model),
        )
        # Learned unconditional embeddings for CFG and Stage-1 unlabelled pieces.
        null_c = torch.randn(clap_dim)
        self.null_clap = nn.Parameter(null_c / null_c.norm())
        self.null_t5 = nn.Parameter(torch.randn(1, 1, d_t5) * 0.02)
        self.null_slots = nn.Parameter(torch.randn(1, n_queries + n_clap_slots, d_model) * 0.02)

    def forward(
        self,
        t5: torch.Tensor,
        t5_mask: torch.Tensor,
        clap: torch.Tensor,
        drop_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Returns cond_kv [B, n_queries + n_clap_slots, d_model]."""
        b = clap.shape[0]
        device = clap.device
        dtype = self.t5_proj.weight.dtype

        if drop_mask is None:
            drop_mask = torch.zeros(b, dtype=torch.bool, device=device)
        keep = ~drop_mask

        clap_in = torch.where(keep[:, None], clap.to(dtype), self.null_clap[None, :].to(dtype))
        clap_slots = self.clap_proj(clap_in).view(b, self.n_clap_slots, self.d_model)

        # Ensure at least token 0 is unmasked so MHA never produces NaNs on fully masked rows.
        valid_mask = t5_mask.bool().clone()
        empty_rows = ~valid_mask.any(dim=1)
        if empty_rows.any():
            valid_mask[empty_rows, 0] = True
        t5_in = t5.to(dtype)
        t5_in = torch.where(keep[:, None, None], t5_in, self.null_t5.to(dtype).expand_as(t5_in))
        kpm = ~valid_mask
        kpm = torch.where(drop_mask[:, None], torch.zeros_like(kpm), kpm)

        kv = self.t5_proj(t5_in)
        q = self.queries.expand(b, -1, -1).to(dtype)
        for layer in self.layers:
            q = layer(q, kv, key_padding_mask=kpm)

        out = torch.cat([q, clap_slots], dim=1)
        return torch.where(drop_mask[:, None, None], self.null_slots.to(dtype).expand_as(out), out)


class ProgressTrajectoryPlanner(nn.Module):
    """Map piece progress phi in [0, 1] + text conditioning to a 10-d emotion/texture wave."""

    def __init__(self, d_model: int, n_axes: int = N_WAVE_AXES, n_freqs: int = 8):
        super().__init__()
        self.register_buffer("freqs", (2.0 ** torch.arange(n_freqs, dtype=torch.float32)) * math.pi, persistent=False)
        self.phi_proj = nn.Sequential(
            nn.Linear(2 * n_freqs + 1, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.attn = nn.MultiheadAttention(d_model, num_heads=min(8, max(1, d_model // 64)), batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, n_axes),
        )

    def forward(self, cond_kv: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
        """phi: [B, T] in [0, 1] -> predicted wave [B, T, 10] in (0, 1)."""
        p = phi.float().clamp(0.0, 1.0).unsqueeze(-1)
        ang = p * self.freqs.view(1, 1, -1)
        feat = torch.cat([p, torch.sin(ang), torch.cos(ang)], dim=-1).to(cond_kv.dtype)
        q = self.phi_proj(feat)
        h = self.norm(q + self.attn(q, cond_kv, cond_kv, need_weights=False)[0])
        return torch.sigmoid(self.head(h).float())


def encode_texts_offline(
    texts: list[str],
    t5_model_name: str = "google/flan-t5-large",
    clap_model_name: str = "laion/clap-htsat-unfused",
    max_len: int = 64,
    batch_size: int = 64,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode texts with frozen Flan-T5 encoder + CLAP, then free VRAM."""
    from transformers import AutoTokenizer, ClapModel, ClapProcessor, T5EncoderModel

    dev = torch.device(device)
    dtype = torch.bfloat16 if dev.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    n = len(texts)

    if n == 0:
        raise ValueError("no texts to encode")

    t5_tok = AutoTokenizer.from_pretrained(t5_model_name)
    t5_enc = T5EncoderModel.from_pretrained(t5_model_name, dtype=dtype).to(dev).eval()
    t5_chunks, mask_chunks = [], []
    with torch.inference_mode():
        for s in range(0, n, batch_size):
            batch = texts[s:s + batch_size]
            enc = t5_tok(batch, return_tensors="pt", padding="max_length", truncation=True, max_length=max_len)
            enc = {k: v.to(dev) for k, v in enc.items()}
            h = t5_enc(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state
            if not torch.isfinite(h).all():
                raise RuntimeError(f"non-finite T5 embedding at batch {s}")
            t5_chunks.append(h.to(torch.float16).cpu())
            mask_chunks.append(enc["attention_mask"].to(torch.uint8).cpu())
    del t5_enc, t5_tok
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    clap_proc = ClapProcessor.from_pretrained(clap_model_name)
    clap_enc = ClapModel.from_pretrained(clap_model_name, dtype=dtype).to(dev).eval()
    clap_chunks = []
    with torch.inference_mode():
        for s in range(0, n, batch_size):
            batch = texts[s:s + batch_size]
            inp = {k: v.to(dev) for k, v in clap_proc(text=batch, return_tensors="pt", padding=True, truncation=True).items()}
            e = clap_text_features(clap_enc, inp)
            if not torch.isfinite(e).all():
                raise RuntimeError(f"non-finite CLAP embedding at batch {s}")
            clap_chunks.append(e.to(torch.float16).cpu())
    del clap_enc, clap_proc
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return torch.cat(t5_chunks, dim=0), torch.cat(mask_chunks, dim=0), torch.cat(clap_chunks, dim=0)
