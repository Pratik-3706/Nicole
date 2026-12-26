"""Exact 88-string and multi-pedal acoustic wave field via parallel cummax scan."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from core.particles import DUR_CENTERS, F_CC64, F_CC67, F_DUR, F_PITCH, F_TYPE, F_VEL, N_PITCH, T_NOTE


def _build_harmonic_matrix() -> torch.Tensor:
    """Upper-overtone sympathetic coupling matrix K_harm [88, 88]."""
    k = torch.zeros(N_PITCH, N_PITCH, dtype=torch.float32)
    overtones = [(12, 1.0 / 4), (19, 1.0 / 9), (24, 1.0 / 16), (28, 1.0 / 25), (31, 1.0 / 36), (36, 1.0 / 49)]
    for p in range(N_PITCH):
        for off, w in overtones:
            if p + off < N_PITCH:
                k[p + off, p] = w
    row_sum = k.sum(dim=-1, keepdim=True).clamp(min=1.0)
    return k / row_sum


def _build_roughness_matrix() -> torch.Tensor:
    """Plomp-Levelt critical-band roughness matrix K_rough [88, 88]."""
    p = torch.arange(N_PITCH, dtype=torch.float32)
    diff = (p[:, None] - p[None, :]).abs()
    mask = (diff > 0).float()
    # Strongest beating at minor/major 2nd and tritone; heavier in the bass.
    r = (
        torch.exp(-0.5 * ((diff - 1.1) / 0.75) ** 2)
        + 0.45 * torch.exp(-0.5 * ((diff - 2.0) / 0.75) ** 2)
        + 0.30 * torch.exp(-0.5 * ((diff - 6.0) / 0.90) ** 2)
    )
    mean_p = 0.5 * (p[:, None] + p[None, :])
    low_wt = (1.35 - mean_p / 88.0).clamp(0.45, 1.35)
    return r * low_wt * mask


def _build_chroma_tonnetz() -> tuple[torch.Tensor, torch.Tensor]:
    chroma = torch.zeros(N_PITCH, 12, dtype=torch.float32)
    for p in range(N_PITCH):
        chroma[p, (p + 21) % 12] = 1.0
    pcs = torch.arange(12, dtype=torch.float32)
    tonnetz = torch.stack([
        torch.cos(2 * math.pi * 7 * pcs / 12),
        torch.sin(2 * math.pi * 7 * pcs / 12),
        torch.cos(2 * math.pi * 3 * pcs / 12),
        torch.sin(2 * math.pi * 3 * pcs / 12),
        torch.cos(2 * math.pi * 4 * pcs / 12),
        torch.sin(2 * math.pi * 4 * pcs / 12),
    ], dim=-1)  # [12, 6]
    return chroma, tonnetz


class AcousticWaveField(nn.Module):
    """Causal piecewise-analytic grand-piano string/damper resonator."""

    def __init__(self, d_out: int):
        super().__init__()
        p_norm = torch.linspace(0.0, 1.0, N_PITCH)
        # Three fixed T60 decay bases: dry, concert grand, warm resonant.
        base_open = torch.exp(math.log(0.12) + p_norm * (math.log(1.8) - math.log(0.12)))
        alpha_open = torch.stack([base_open * 1.35, base_open * 1.0, base_open * 0.72], dim=0)
        base_damp = 10.0 + 12.0 * p_norm
        alpha_damp = torch.stack([base_damp * 1.25, base_damp * 1.0, base_damp * 0.80], dim=0)

        self.register_buffer("alpha_open", alpha_open, persistent=False)        # [3, 88]
        self.register_buffer("alpha_damp", alpha_damp, persistent=False)        # [3, 88]
        self.register_buffer("k_harm", _build_harmonic_matrix(), persistent=False)
        self.register_buffer("k_rough", _build_roughness_matrix(), persistent=False)
        chroma, tonnetz = _build_chroma_tonnetz()
        self.register_buffer("chroma_mat", chroma, persistent=False)
        self.register_buffer("tonnetz_mat", tonnetz, persistent=False)
        self.register_buffer("dur_centers", torch.from_numpy(DUR_CENTERS), persistent=False)

        self.basis_mix = nn.Linear(3, 1, bias=False)
        with torch.no_grad():
            self.basis_mix.weight.fill_(1.0 / 3.0)
        self.symp_gain = nn.Parameter(torch.tensor(0.15))
        self.out_proj = nn.Linear(N_PITCH + 12 + 6 + 2, d_out)

    def _readout_features(self, r_mix: torch.Tensor, cc64: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute [..., 108] acoustic feature vector and scalar roughness."""
        g_sus = (cc64.float() / 4.0).unsqueeze(-1)
        symp = torch.matmul(r_mix, self.k_harm.T)
        r_tilde = r_mix + self.symp_gain.clamp(0.0, 0.5) * g_sus * symp
        log_r = torch.log1p(r_tilde.clamp(min=0.0))
        chroma = torch.matmul(r_tilde, self.chroma_mat)
        chroma_n = chroma / chroma.sum(dim=-1, keepdim=True).clamp(min=1e-4)
        tonnetz = torch.matmul(chroma_n, self.tonnetz_mat)
        rough = (r_tilde * torch.matmul(r_tilde, self.k_rough)).sum(dim=-1, keepdim=True)
        rough_log = torch.log1p(rough.clamp(min=0.0))
        trapped = (g_sus * r_tilde).sum(dim=-1, keepdim=True) / 8.0
        feats = torch.cat([log_r, chroma_n, tonnetz, rough_log, trapped], dim=-1)
        return feats, rough_log.squeeze(-1)

    def _mix_bases(self, r_bases: torch.Tensor) -> torch.Tensor:
        # r_bases: [..., 3, 88] -> [..., 88]
        w = torch.softmax(self.basis_mix.weight.view(-1), dim=0).to(r_bases.dtype)
        return torch.einsum("c,...cp->...p", w, r_bases)

    def compute_sequence(self, events: torch.Tensor, times_s: torch.Tensor) -> dict[str, torch.Tensor]:
        """Exact parallel scan over [B, N] events. Returns strictly causal states at t_k^+."""
        b, n, _ = events.shape
        device = events.device
        t_f = times_s.float()

        is_note = (events[..., F_TYPE] == T_NOTE)
        pitch = events[..., F_PITCH].clamp(0, N_PITCH - 1).long()
        vel = events[..., F_VEL].float()
        dur_s = self.dur_centers[events[..., F_DUR].clamp(0, 31).long()]
        cc64 = events[..., F_CC64].float()
        cc67 = events[..., F_CC67].float()

        # Parameter-free physics scan runs outside autograd to avoid retaining scan buffers.
        with torch.no_grad():
            # One CUDA cummax tracks the latest active finger-release time for every key.
            t_end = torch.where(is_note, t_f + dur_s, torch.zeros_like(t_f))
            end_mat = torch.zeros(b, n, N_PITCH, dtype=torch.float32, device=device)
            end_mat.scatter_add_(2, pitch.unsqueeze(-1), t_end.unsqueeze(-1))
            t_off = torch.cummax(end_mat, dim=1).values  # [B, N, 88]

            zero_t = torch.zeros(b, 1, dtype=torch.float32, device=device)
            zero_p = torch.zeros(b, 1, N_PITCH, dtype=torch.float32, device=device)
            t_prev = torch.cat([zero_t, t_f[:, :-1]], dim=1)
            t_off_prev = torch.cat([zero_p, t_off[:, :-1]], dim=1)
            cc64_prev = torch.cat([zero_t, cc64[:, :-1]], dim=1)

            dt = (t_f - t_prev).clamp(min=0.0).unsqueeze(-1)              # [B, N, 1]
            dt_held = (t_off_prev - t_prev.unsqueeze(-1)).clamp(min=0.0).minimum(dt)
            dt_free = (dt - dt_held).clamp(min=0.0)

            g_prev = (cc64_prev / 4.0).view(b, n, 1, 1)
            a_open = self.alpha_open.view(1, 1, 3, N_PITCH)
            a_damp = self.alpha_damp.view(1, 1, 3, N_PITCH)
            eff_free = g_prev * a_open + (1.0 - g_prev) * a_damp
            decay = torch.exp(-(a_open * dt_held.unsqueeze(2) + eff_free * dt_free.unsqueeze(2)).clamp(max=40.0))
            decay[:, 0] = 0.0

            amp = ((vel + 1.0) / 32.0) * (1.0 - 0.15 * cc67)
            amp = torch.where(is_note, amp, torch.zeros_like(amp))
            imp = torch.zeros(b, n, N_PITCH, dtype=torch.float32, device=device)
            imp.scatter_add_(2, pitch.unsqueeze(-1), amp.unsqueeze(-1))
            imp3 = imp.unsqueeze(2).expand(b, n, 3, N_PITCH).contiguous()

            # Parallel Hillis-Steele inclusive linear recurrence scan: r_k = a_k * r_{k-1} + b_k
            a_s = decay
            b_s = imp3
            step = 1
            while step < n:
                b_next = b_s.clone()
                a_next = a_s.clone()
                b_next[:, step:] = a_s[:, step:] * b_s[:, :-step] + b_s[:, step:]
                a_next[:, step:] = a_s[:, step:] * a_s[:, :-step]
                a_s, b_s = a_next, b_next
                step <<= 1

            r_post = b_s  # [B, N, 3, 88]
        r_mix = self._mix_bases(r_post)
        feats, rough = self._readout_features(r_mix, cc64)
        emb = self.out_proj(feats.to(self.out_proj.weight.dtype))
        return {
            "emb": emb,
            "r_post": r_post,
            "r_mix": r_mix,
            "t_off": t_off,
            "rough": rough,
        }

    def decay_pre_strike(
        self,
        r_post: torch.Tensor,
        t_off: torch.Tensor,
        t_prev: torch.Tensor,
        dt_next: torch.Tensor,
        cc64_prev: torch.Tensor,
    ) -> torch.Tensor:
        """Analytically decay post-strike state r_post by dt_next to pre-strike instant t_next^-."""
        # Supports [B, N, 3, 88] or [B, 3, 88]
        squeeze = r_post.ndim == 3
        if squeeze:
            r_post = r_post.unsqueeze(1)
            t_off = t_off.unsqueeze(1)
            t_prev = t_prev.unsqueeze(1)
            dt_next = dt_next.unsqueeze(1)
            cc64_prev = cc64_prev.unsqueeze(1)
        b, n, _, _ = r_post.shape
        dt = dt_next.float().clamp(min=0.0).unsqueeze(-1)
        dt_held = (t_off.float() - t_prev.float().unsqueeze(-1)).clamp(min=0.0).minimum(dt)
        dt_free = (dt - dt_held).clamp(min=0.0)
        g_prev = (cc64_prev.float() / 4.0).view(b, n, 1, 1)
        a_open = self.alpha_open.view(1, 1, 3, N_PITCH)
        a_damp = self.alpha_damp.view(1, 1, 3, N_PITCH)
        eff_free = g_prev * a_open + (1.0 - g_prev) * a_damp
        decay = torch.exp(-(a_open * dt_held.unsqueeze(2) + eff_free * dt_free.unsqueeze(2)).clamp(max=40.0))
        r_pre = r_post.float() * decay
        r_pre_mix = self._mix_bases(r_pre)
        return r_pre_mix.squeeze(1) if squeeze else r_pre_mix

    def spatial_features(
        self,
        r_pre_mix: torch.Tensor,
        hand_lh: torch.Tensor,
        hand_rh: torch.Tensor,
    ) -> torch.Tensor:
        """Build 5-channel [..., 5, 88] physical field for the 1D pitch-interval conv."""
        keys = torch.arange(N_PITCH, device=r_pre_mix.device, dtype=torch.float32)
        symp = torch.matmul(r_pre_mix, self.k_harm.T)
        rough = torch.matmul(r_pre_mix, self.k_rough)
        g_lh = torch.exp(-0.5 * ((keys - hand_lh.float().unsqueeze(-1)) / 6.0) ** 2)
        g_rh = torch.exp(-0.5 * ((keys - hand_rh.float().unsqueeze(-1)) / 6.0) ** 2)
        return torch.stack([
            torch.log1p(r_pre_mix.clamp(min=0.0)),
            torch.log1p(symp.clamp(min=0.0)),
            torch.log1p(rough.clamp(min=0.0)),
            g_lh,
            g_rh,
        ], dim=-2)

    def init_state(self, batch: int, device) -> dict[str, torch.Tensor]:
        return {
            "r_post": torch.zeros(batch, 3, N_PITCH, dtype=torch.float32, device=device),
            "t_off": torch.zeros(batch, N_PITCH, dtype=torch.float32, device=device),
            "t_prev": torch.zeros(batch, dtype=torch.float32, device=device),
            "cc64_prev": torch.zeros(batch, dtype=torch.float32, device=device),
            "hand_lh": torch.full((batch,), 27.0, dtype=torch.float32, device=device),
            "hand_rh": torch.full((batch,), 47.0, dtype=torch.float32, device=device),
        }

    def step_state(self, event: torch.Tensor, t_cur: torch.Tensor, state: dict[str, torch.Tensor]):
        """Single-step O(88) acoustic update for autoregressive generation."""
        b = event.shape[0]
        dt = (t_cur.float() - state["t_prev"]).clamp(min=0.0).unsqueeze(-1)
        dt_held = (state["t_off"] - state["t_prev"].unsqueeze(-1)).clamp(min=0.0).minimum(dt)
        dt_free = (dt - dt_held).clamp(min=0.0)
        g_prev = (state["cc64_prev"] / 4.0).view(b, 1, 1)
        a_open = self.alpha_open.unsqueeze(0)
        a_damp = self.alpha_damp.unsqueeze(0)
        eff_free = g_prev * a_open + (1.0 - g_prev) * a_damp
        decay = torch.exp(-(a_open * dt_held.unsqueeze(1) + eff_free * dt_free.unsqueeze(1)).clamp(max=40.0))

        is_note = (event[:, F_TYPE] == T_NOTE)
        pitch = event[:, F_PITCH].clamp(0, N_PITCH - 1).long()
        vel = event[:, F_VEL].float()
        dur_s = self.dur_centers[event[:, F_DUR].clamp(0, 31).long()]
        cc64 = event[:, F_CC64].float()
        cc67 = event[:, F_CC67].float()

        amp = torch.where(is_note, ((vel + 1.0) / 32.0) * (1.0 - 0.15 * cc67), torch.zeros_like(vel))
        imp = torch.zeros(b, N_PITCH, dtype=torch.float32, device=event.device)
        imp.scatter_add_(1, pitch.unsqueeze(-1), amp.unsqueeze(-1))
        r_post = state["r_post"] * decay + imp.unsqueeze(1)

        t_end = torch.where(is_note, t_cur.float() + dur_s, torch.zeros_like(t_cur.float()))
        end_vec = torch.zeros(b, N_PITCH, dtype=torch.float32, device=event.device)
        end_vec.scatter_(1, pitch.unsqueeze(-1), t_end.unsqueeze(-1))
        t_off = torch.maximum(state["t_off"], end_vec)

        # Track EMA hand centroids per hand for ergonomic pitch bias.
        voice = event[:, 5]
        is_lh = is_note & (voice <= 1)
        is_rh = is_note & (voice >= 2)
        hand_lh = torch.where(is_lh, 0.75 * state["hand_lh"] + 0.25 * pitch.float(), state["hand_lh"])
        hand_rh = torch.where(is_rh, 0.75 * state["hand_rh"] + 0.25 * pitch.float(), state["hand_rh"])

        new_state = {
            "r_post": r_post,
            "t_off": t_off,
            "t_prev": t_cur.float(),
            "cc64_prev": cc64,
            "hand_lh": hand_lh,
            "hand_rh": hand_rh,
        }
        r_mix = self._mix_bases(r_post)
        feats, rough = self._readout_features(r_mix, cc64)
        emb = self.out_proj(feats.to(self.out_proj.weight.dtype))
        return emb, new_state, rough
