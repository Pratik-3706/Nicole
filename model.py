"""From-scratch decoder-only Transformer for text-conditioned symbolic music generation.

Architecture:
  * RMSNorm pre-norm blocks, SwiGLU FFN, rotary position embeddings (RoPE)
  * causal self-attention via F.scaled_dot_product_attention(is_causal=True)
  * CLAP conditioning: 2-layer MLP maps a 512-d (L2-normalised) CLAP text embedding to
    `n_prefix` continuous soft-prefix vectors that are prepended to the token embeddings
  * a learned null embedding (in CLAP space) replaces the CLAP embedding with probability
    `cond_drop_prob` during training, enabling classifier-free guidance at inference
  * optional gradient checkpointing per block; optional KV cache for incremental decoding
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class ModelConfig:
    vocab_size: int
    pad_id: int = 0
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    ffn_hidden: int = 1024
    max_seq_len: int = 1024        # discrete tokens per training window (prefix is extra)
    n_prefix: int = 8
    clap_dim: int = 512
    cond_hidden: int = 1024
    cond_drop_prob: float = 0.10
    dropout: float = 0.1
    rope_base: float = 10000.0

    def to_dict(self):
        return asdict(self)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return xf.to(x.dtype) * self.weight


class Rotary(nn.Module):
    def __init__(self, head_dim: int, base: float, max_pos: int):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build(max_pos)

    def _build(self, n: int):
        t = torch.arange(n, device=self.inv_freq.device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)

    def forward(self, q, k, start: int):
        # q, k: (B, H, T, Dh)
        T = q.shape[-2]
        if start + T > self.cos.shape[0]:
            self._build(max(start + T, 2 * self.cos.shape[0]))
        cos = self.cos[start:start + T].to(q.dtype)
        sin = self.sin[start:start + T].to(q.dtype)
        return _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)


def _apply_rope(x, cos, sin):
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return out.flatten(-2)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.dropout = cfg.dropout

    def forward(self, x, rope: Rotary, start: int = 0, kv_cache: dict | None = None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k = rope(q, k, start)
        if kv_cache is not None:
            if "k" in kv_cache:
                k = torch.cat([kv_cache["k"], k], dim=2)
                v = torch.cat([kv_cache["v"], v], dim=2)
            kv_cache["k"], kv_cache["v"] = k, v
        Tk = k.shape[2]
        if Tk == T:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                               dropout_p=self.dropout if self.training else 0.0)
        else:
            # incremental decoding: queries are the last T positions of a Tk-long sequence
            i = torch.arange(Tk - T, Tk, device=x.device)[:, None]
            j = torch.arange(Tk, device=x.device)[None, :]
            mask = j <= i
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        y = y.transpose(1, 2).reshape(B, T, C)
        return self.proj(y)


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
        self.w_down = nn.Linear(cfg.ffn_hidden, cfg.d_model, bias=False)

    def forward(self, x):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = Attention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, rope, start=0, kv_cache=None):
        x = x + self.drop(self.attn(self.norm1(x), rope, start, kv_cache))
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x


class CondProjector(nn.Module):
    """2-layer MLP: CLAP (512) -> n_prefix soft tokens of size d_model."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_prefix, self.d = cfg.n_prefix, cfg.d_model
        self.fc1 = nn.Linear(cfg.clap_dim, cfg.cond_hidden)
        self.fc2 = nn.Linear(cfg.cond_hidden, cfg.n_prefix * cfg.d_model)

    def forward(self, e):
        h = F.gelu(self.fc1(e))
        return self.fc2(h).view(e.shape[0], self.n_prefix, self.d)


class MusicTransformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.cond_proj = CondProjector(cfg)
        # learned null conditioning, lives in CLAP space (unit-norm init like real embeddings)
        null = torch.randn(cfg.clap_dim)
        self.null_emb = nn.Parameter(null / null.norm())
        self.emb_drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.norm_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.rope = Rotary(cfg.d_model // cfg.n_heads, cfg.rope_base, cfg.max_seq_len + cfg.n_prefix + 64)
        self.gradient_checkpointing = False
        self.apply(self._init)
        for n, p in self.named_parameters():
            if n.endswith("proj.weight") or n.endswith("w_down.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    # ---- conditioning ----
    def prefix(self, clap: torch.Tensor, drop_mask: torch.Tensor | None = None) -> torch.Tensor:
        """clap: (B, 512). drop_mask: (B,) bool -> use null embedding for those rows."""
        if drop_mask is not None:
            clap = torch.where(drop_mask[:, None], self.null_emb[None, :].to(clap.dtype), clap)
        return self.cond_proj(clap)

    def null_clap(self, batch: int) -> torch.Tensor:
        return self.null_emb[None, :].expand(batch, -1)

    # ---- forward ----
    def forward(self, tokens: torch.Tensor, clap: torch.Tensor, cond_drop: bool | None = None,
                null_mask: torch.Tensor | None = None):
        """Training / full-sequence forward.

        tokens: (B, L) discrete input tokens. clap: (B, 512).
        null_mask: optional (B,) bool, True where no matching text exists: those rows always use the
        learned null embedding (in addition to the random condition dropout during training).
        Returns logits for the L discrete positions only: (B, L, V).
        logits[:, i] is the prediction for the token that follows tokens[:, i].
        The K prefix positions produce no logits and receive no loss.
        """
        B, L = tokens.shape
        if cond_drop is None:
            cond_drop = self.training
        drop_mask = None
        if cond_drop and self.cfg.cond_drop_prob > 0:
            drop_mask = torch.rand(B, device=tokens.device) < self.cfg.cond_drop_prob
        if null_mask is not None:
            drop_mask = null_mask if drop_mask is None else (drop_mask | null_mask)
        pre = self.prefix(clap, drop_mask)
        x = torch.cat([pre.to(self.tok_emb.weight.dtype), self.tok_emb(tokens)], dim=1)
        x = self.emb_drop(x)
        for blk in self.blocks:
            if self.gradient_checkpointing and self.training:
                x = checkpoint(blk, x, self.rope, 0, None, use_reentrant=False)
            else:
                x = blk(x, self.rope, 0, None)
        x = self.norm_f(x[:, self.cfg.n_prefix:])
        return self.lm_head(x)

    # ---- incremental decoding ----
    @torch.no_grad()
    def start_cache(self, tokens: torch.Tensor, clap: torch.Tensor):
        """Run prefix + tokens, return (last-position logits, cache). clap rows already chosen
        (pass null embedding rows explicitly for the unconditional branch)."""
        caches = [dict() for _ in self.blocks]
        pre = self.prefix(clap)
        x = torch.cat([pre.to(self.tok_emb.weight.dtype), self.tok_emb(tokens)], dim=1)
        for blk, c in zip(self.blocks, caches):
            x = blk(x, self.rope, 0, c)
        logits = self.lm_head(self.norm_f(x[:, -1:]))[:, 0]
        return logits, {"layers": caches, "pos": x.shape[1]}

    @torch.no_grad()
    def step_cache(self, token: torch.Tensor, cache: dict):
        """token: (B,) next input token. Returns logits (B, V) for the following position."""
        x = self.tok_emb(token[:, None])
        start = cache["pos"]
        for blk, c in zip(self.blocks, cache["layers"]):
            x = blk(x, self.rope, start, c)
        cache["pos"] = start + 1
        return self.lm_head(self.norm_f(x))[:, 0]
