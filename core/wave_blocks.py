"""Hybrid Wave-Particle backbone layers: Gated-DeltaNet waves and GQA particle attention."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _fla_chunk_gdr
except Exception:
    _fla_chunk_gdr = None


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return xf.to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, ffn_hidden: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, ffn_hidden, bias=False)
        self.w_up = nn.Linear(d_model, ffn_hidden, bias=False)
        self.w_down = nn.Linear(ffn_hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class AdaLNZero(nn.Module):
    """Modulate pre-norm activations and residual gates from the 10-d emotion wave."""

    def __init__(self, d_model: int, cond_dim: int = 10):
        super().__init__()
        self.proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 6 * d_model),
        )
        nn.init.zeros_(self.proj[1].weight)
        nn.init.zeros_(self.proj[1].bias)

    def forward(self, e: torch.Tensor):
        # e: [B, N, cond_dim] -> 6 tensors of [B, N, d_model]
        return self.proj(e).chunk(6, dim=-1)


def _apply_rope_pairs(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    # x: [B, H, N, D], freqs: [B, 1, N, D//2]
    cos = freqs.cos().to(x.dtype)
    sin = freqs.sin().to(x.dtype)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


class DualClockRotary(nn.Module):
    """RoPE rotating 75% of channels by musical beat time and 25% by physical seconds."""

    def __init__(self, head_dim: int):
        super().__init__()
        n_pairs = head_dim // 2
        n_beat = max(1, (n_pairs * 3) // 4)
        n_sec = n_pairs - n_beat

        periods = [0.125, 1.0 / 6, 0.25, 1.0 / 3, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 32.0, 64.0, 128.0, 256.0]
        p_idx = torch.linspace(0, len(periods) - 1, n_beat)
        p_vals = torch.tensor(
            [periods[int(round(i.item()))] for i in p_idx], dtype=torch.float32
        )
        self.register_buffer("omega_beat_0", 2.0 * math.pi / p_vals, persistent=False)
        self.delta_beat = nn.Parameter(torch.zeros(n_beat))

        if n_sec > 0:
            sec_periods = torch.exp(torch.linspace(math.log(0.05), math.log(30.0), n_sec))
            self.register_buffer("omega_sec_0", 2.0 * math.pi / sec_periods, persistent=False)
            self.delta_sec = nn.Parameter(torch.zeros(n_sec))
        else:
            self.register_buffer("omega_sec_0", torch.zeros(0), persistent=False)
            self.delta_sec = None

    def forward(self, q: torch.Tensor, k: torch.Tensor, beats: torch.Tensor, times_s: torch.Tensor):
        w_beat = self.omega_beat_0 * torch.exp(0.1 * torch.tanh(self.delta_beat))
        f_beat = beats.float().unsqueeze(-1) * w_beat.view(1, 1, -1)
        if self.delta_sec is not None and self.omega_sec_0.numel() > 0:
            w_sec = self.omega_sec_0 * torch.exp(0.1 * torch.tanh(self.delta_sec))
            f_sec = times_s.float().unsqueeze(-1) * w_sec.view(1, 1, -1)
            freqs = torch.cat([f_beat, f_sec], dim=-1)
        else:
            freqs = f_beat
        freqs = freqs.unsqueeze(1)  # [B, 1, N, D//2]
        return _apply_rope_pairs(q, freqs), _apply_rope_pairs(k, freqs)


class SpatioTemporalRotary(nn.Module):
    """2D RoPE rotating 75% of channels by beat time and 25% by pitch index."""

    def __init__(self, head_dim: int):
        super().__init__()
        n_pairs = head_dim // 2
        n_beat = max(1, (n_pairs * 3) // 4)
        n_pitch = n_pairs - n_beat
        b_periods = torch.exp(torch.linspace(math.log(0.125), math.log(256.0), n_beat))
        self.register_buffer("omega_beat", 2.0 * math.pi / b_periods, persistent=False)
        if n_pitch > 0:
            p_periods = torch.exp(torch.linspace(math.log(2.0), math.log(88.0), n_pitch))
            self.register_buffer("omega_pitch", 2.0 * math.pi / p_periods, persistent=False)
        else:
            self.register_buffer("omega_pitch", torch.zeros(0), persistent=False)

    def forward(self, q: torch.Tensor, k: torch.Tensor, beats: torch.Tensor, pitches: torch.Tensor):
        f_b = beats.float().unsqueeze(-1) * self.omega_beat.view(1, 1, -1)
        if self.omega_pitch.numel() > 0:
            f_p = pitches.float().unsqueeze(-1) * self.omega_pitch.view(1, 1, -1)
            freqs = torch.cat([f_b, f_p], dim=-1)
        else:
            freqs = f_b
        freqs = freqs.unsqueeze(1)
        return _apply_rope_pairs(q, freqs), _apply_rope_pairs(k, freqs)


def chunk_gated_delta_wy(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 32,
    init_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact chunkwise WY gated delta-rule recurrence in FP32.

    Recurrence: S_t = exp(g_t) * S_{t-1} * (I - beta_t k_t k_t^T) + beta_t v_t k_t^T,
                o_t = S_t q_t.
    Shapes: q, k, v [B, H, N, D]; g, beta [B, H, N]; g <= 0.
    """
    b, h, n, d = q.shape
    c = chunk_size
    pad_n = (c - (n % c)) % c

    qf = q.float()
    kf = k.float()
    vf = v.float()
    gf = g.float().clamp(max=0.0)
    bf = beta.float()

    if pad_n > 0:
        qf = F.pad(qf, (0, 0, 0, pad_n))
        kf = F.pad(kf, (0, 0, 0, pad_n))
        vf = F.pad(vf, (0, 0, 0, pad_n))
        gf = F.pad(gf, (0, pad_n), value=0.0)
        bf = F.pad(bf, (0, pad_n), value=0.0)

    m = qf.shape[2] // c
    qc = qf.view(b, h, m, c, d)
    kc = kf.view(b, h, m, c, d)
    vc = vf.view(b, h, m, c, d)
    gc = gf.view(b, h, m, c)
    bc = bf.view(b, h, m, c)

    gamma = torch.cumsum(gc, dim=-1)  # [B, H, M, C], <= 0
    idx = torch.arange(c, device=q.device)
    strict_lower = idx[:, None] > idx[None, :]
    lower_eq = idx[:, None] >= idx[None, :]

    # Mask BEFORE exp so positive differences in the upper triangle never overflow.
    diff = gamma.unsqueeze(-1) - gamma.unsqueeze(-2)  # [B, H, M, C, C]
    decay = torch.exp(diff.clamp(max=0.0))
    decay_strict = decay.masked_fill(~strict_lower, 0.0)
    decay_eq = decay.masked_fill(~lower_eq, 0.0)
    del diff, decay

    kk = torch.matmul(kc, kc.transpose(-1, -2))
    a_mat = bc.unsqueeze(-1) * decay_strict * kk
    del decay_strict, kk
    eye = torch.eye(c, device=q.device, dtype=torch.float32)
    lhs = eye + a_mat
    del a_mat

    rhs_v = bc.unsqueeze(-1) * vc
    rhs_k = (bc * torch.exp(gamma)).unsqueeze(-1) * kc
    rhs = torch.cat([rhs_v, rhs_k], dim=-1)  # [B, H, M, C, 2D]
    del rhs_v, rhs_k
    solved = torch.linalg.solve_triangular(lhs, rhs, upper=False, unitriangular=True)
    del lhs, rhs
    u0, w_wy = solved[..., :d], solved[..., d:]
    del solved

    qk = torch.matmul(qc, kc.transpose(-1, -2))
    mask_qk = decay_eq * qk
    del decay_eq, qk
    q_scaled = qc * torch.exp(gamma).unsqueeze(-1)
    gamma_last = gamma[..., -1:]  # [B, H, M, 1]
    k_to_end = kc * torch.exp((gamma_last - gamma).clamp(max=0.0)).unsqueeze(-1)
    chunk_decay = torch.exp(gamma_last).unsqueeze(-1)  # [B, H, M, 1, 1]

    state = (
        torch.zeros(b, h, d, d, device=q.device, dtype=torch.float32)
        if init_state is None
        else init_state.float().clone()
    )
    outs = []
    for ci in range(m):
        st_t = state.transpose(-1, -2)
        u_c = u0[:, :, ci] - torch.matmul(w_wy[:, :, ci], st_t)
        o_c = torch.matmul(q_scaled[:, :, ci], st_t) + torch.matmul(mask_qk[:, :, ci], u_c)
        state = chunk_decay[:, :, ci] * state + torch.matmul(u_c.transpose(-1, -2), k_to_end[:, :, ci])
        outs.append(o_c)

    out = torch.cat(outs, dim=2)[:, :, :n, :]
    return out.to(q.dtype), state


class MusicalTimeGatedDeltaWave(nn.Module):
    """O(N) oscillatory gated delta-rule wave layer with O(1) inference state."""

    def __init__(self, d_model: int, n_heads: int, ffn_hidden: int, dropout: float = 0.1, chunk_size: int = 32):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.chunk_size = chunk_size

        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.g_proj = nn.Linear(d_model, n_heads)
        self.beta_proj = nn.Linear(d_model, n_heads)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.rope = DualClockRotary(self.head_dim)

        # Initialize decay half-lives log-spaced across [0.5, 128] beats.
        half_lives = torch.exp(torch.linspace(math.log(0.5), math.log(128.0), n_heads))
        lambdas = math.log(2.0) / half_lives
        init_bias = torch.log(torch.expm1(lambdas).clamp(min=1e-4))
        with torch.no_grad():
            nn.init.zeros_(self.g_proj.weight)
            self.g_proj.bias.copy_(init_bias)
            nn.init.zeros_(self.beta_proj.weight)
            self.beta_proj.bias.fill_(0.0)

        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, ffn_hidden)
        self.adaln = AdaLNZero(d_model)
        self.drop = nn.Dropout(dropout)

    def _wave_op(
        self,
        h: torch.Tensor,
        beats: torch.Tensor,
        times_s: torch.Tensor,
        dtau: torch.Tensor,
        state: torch.Tensor | None = None,
    ):
        b, n, _ = h.shape
        q, k, v = self.qkv(h).view(b, n, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q = F.normalize(q.float(), dim=-1, eps=1e-6).to(h.dtype)
        k = F.normalize(k.float(), dim=-1, eps=1e-6).to(h.dtype)
        q, k = self.rope(q, k, beats, times_s)

        lam = F.softplus(self.g_proj(h).float())  # [B, N, H]
        g = -(lam * dtau.float().clamp(min=0.0).unsqueeze(-1)).transpose(1, 2)  # [B, H, N] <= 0
        beta = torch.sigmoid(self.beta_proj(h).float()).transpose(1, 2)          # [B, H, N]

        if _fla_chunk_gdr is not None and h.is_cuda and state is None:
            o, new_state = _fla_chunk_gdr(
                q.transpose(1, 2).contiguous(),
                k.transpose(1, 2).contiguous(),
                v.transpose(1, 2).contiguous(),
                g=g.transpose(1, 2).contiguous(),
                beta=beta.transpose(1, 2).contiguous(),
                output_final_state=True,
            )
            o = o.transpose(1, 2)
        else:
            o, new_state = chunk_gated_delta_wy(q, k, v, g, beta, self.chunk_size, init_state=state)

        y = o.transpose(1, 2).reshape(b, n, -1)
        return self.out_proj(y.to(h.dtype)), new_state

    def forward(
        self,
        x: torch.Tensor,
        beats: torch.Tensor,
        times_s: torch.Tensor,
        dtau: torch.Tensor,
        wave_e: torch.Tensor,
        cache: dict | None = None,
    ) -> torch.Tensor:
        s1, sc1, g1, s2, sc2, g2 = self.adaln(wave_e)
        h = self.norm1(x) * (1.0 + sc1.to(x.dtype)) + s1.to(x.dtype)
        if cache is None:
            y, _ = self._wave_op(h, beats, times_s, dtau, state=None)
        else:
            y, new_state = self._wave_op(h, beats, times_s, dtau, state=cache.get("state"))
            cache["state"] = new_state
        x = x + self.drop((1.0 + g1.to(x.dtype)) * y)
        h2 = self.norm2(x) * (1.0 + sc2.to(x.dtype)) + s2.to(x.dtype)
        x = x + self.drop((1.0 + g2.to(x.dtype)) * self.ffn(h2))
        return x

    def step_state(
        self,
        x: torch.Tensor,
        beat: torch.Tensor,
        time_s: torch.Tensor,
        dtau: torch.Tensor,
        wave_e: torch.Tensor,
        cache: dict,
    ) -> torch.Tensor:
        """Exact single-step O(1)-state update for autoregressive generation."""
        b = x.shape[0]
        s1, sc1, g1, s2, sc2, g2 = self.adaln(wave_e)
        h = self.norm1(x) * (1.0 + sc1.to(x.dtype)) + s1.to(x.dtype)
        q, k, v = self.qkv(h).view(b, 1, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q = F.normalize(q.float(), dim=-1, eps=1e-6).to(h.dtype)
        k = F.normalize(k.float(), dim=-1, eps=1e-6).to(h.dtype)
        q, k = self.rope(q, k, beat.view(b, 1), time_s.view(b, 1))

        qf = q[:, :, 0].float()
        kf = k[:, :, 0].float()
        vf = v[:, :, 0].float()
        lam = F.softplus(self.g_proj(h[:, 0]).float())
        alpha = torch.exp(-(lam * dtau.float().clamp(min=0.0).unsqueeze(-1))).unsqueeze(-1).unsqueeze(-1)
        beta = torch.sigmoid(self.beta_proj(h[:, 0]).float()).unsqueeze(-1)

        state = cache.get("state")
        if state is None:
            state = torch.zeros(b, self.n_heads, self.head_dim, self.head_dim, device=x.device, dtype=torch.float32)
        sk = torch.matmul(state, kf.unsqueeze(-1)).squeeze(-1)
        u = beta * (vf - alpha.squeeze(-1) * sk)
        state = alpha * state + torch.matmul(u.unsqueeze(-1), kf.unsqueeze(-2))
        o = torch.matmul(state, qf.unsqueeze(-1)).squeeze(-1)
        cache["state"] = state

        y = self.out_proj(o.to(h.dtype).reshape(b, 1, -1))
        x = x + (1.0 + g1.to(x.dtype)) * y
        h2 = self.norm2(x) * (1.0 + sc2.to(x.dtype)) + s2.to(x.dtype)
        x = x + (1.0 + g2.to(x.dtype)) * self.ffn(h2)
        return x


class ParticleAttentionBlock(nn.Module):
    """GQA particle attention with 2D (beat, pitch) RoPE and gated text cross-attention."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        ffn_hidden: int,
        is_global: bool = False,
        window_size: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert d_model % n_heads == 0 and n_heads % n_kv_heads == 0
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.is_global = is_global
        self.window_size = window_size
        self.dropout = dropout

        self.norm1 = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.rope = SpatioTemporalRotary(self.head_dim)

        # Gated text cross-attention (gate starts at 0 for clean Stage-1 -> Stage-2 transition).
        self.norm_x = RMSNorm(d_model)
        self.xq = nn.Linear(d_model, d_model, bias=False)
        self.xk = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.xv = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.xo = nn.Linear(d_model, d_model, bias=False)
        self.xattn_gate = nn.Parameter(torch.zeros(1))

        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, ffn_hidden)
        self.adaln = AdaLNZero(d_model)
        self.drop = nn.Dropout(dropout)

    def _self_attn(
        self,
        h: torch.Tensor,
        beats: torch.Tensor,
        pitches: torch.Tensor,
        is_bar: torch.Tensor,
        cache: dict | None = None,
    ) -> torch.Tensor:
        b, n, c = h.shape
        q = self.q_proj(h).view(b, n, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(b, n, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(b, n, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q, k = self.rope(q, k, beats, pitches)

        if cache is not None:
            if "k" in cache:
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
                is_bar_all = torch.cat([cache["is_bar"], is_bar], dim=1)
            else:
                is_bar_all = is_bar
            cache["k"] = k
            cache["v"] = v
            cache["is_bar"] = is_bar_all
        else:
            is_bar_all = is_bar

        tk = k.shape[2]
        dp = self.dropout if self.training and cache is None else 0.0
        if (self.is_global or tk <= self.window_size) and tk == n:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=dp, enable_gqa=True)
        elif self.is_global:
            i = torch.arange(tk - n, tk, device=h.device)[:, None]
            j = torch.arange(tk, device=h.device)[None, :]
            mask = (j <= i).unsqueeze(0).unsqueeze(0)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
        else:
            i = torch.arange(tk - n, tk, device=h.device)[None, :, None]
            j = torch.arange(tk, device=h.device)[None, None, :]
            causal = j <= i
            local = (i - j) < self.window_size
            bar_keep = is_bar_all[:, None, :].bool()
            mask = (causal & (local | bar_keep)).unsqueeze(1)  # [B, 1, N, Tk]
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dp, enable_gqa=True)

        return self.o_proj(y.transpose(1, 2).reshape(b, n, c))

    def _cross_attn(self, x: torch.Tensor, cond_kv: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        h = self.norm_x(x)
        q = self.xq(h).view(b, n, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.xk(cond_kv).view(b, -1, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.xv(cond_kv).view(b, -1, self.n_kv_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=True)
        return self.xo(y.transpose(1, 2).reshape(b, n, c))

    def forward(
        self,
        x: torch.Tensor,
        beats: torch.Tensor,
        pitches: torch.Tensor,
        is_bar: torch.Tensor,
        wave_e: torch.Tensor,
        cond_kv: torch.Tensor,
        cache: dict | None = None,
    ) -> torch.Tensor:
        s1, sc1, g1, s2, sc2, g2 = self.adaln(wave_e)
        h = self.norm1(x) * (1.0 + sc1.to(x.dtype)) + s1.to(x.dtype)
        y = self._self_attn(h, beats, pitches, is_bar, cache=cache)
        x = x + self.drop((1.0 + g1.to(x.dtype)) * y)
        x = x + self.drop(torch.tanh(self.xattn_gate).to(x.dtype) * self._cross_attn(x, cond_kv.to(x.dtype)))
        h2 = self.norm2(x) * (1.0 + sc2.to(x.dtype)) + s2.to(x.dtype)
        x = x + self.drop((1.0 + g2.to(x.dtype)) * self.ffn(h2))
        return x
