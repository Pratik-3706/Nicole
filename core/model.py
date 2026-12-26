"""Nicole LXM 1.0: Wave-Particle Piano Transformer."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from core.common import TIME_SIGNATURES, TS_TICKS
from core.conditioning import MusicalIntentQFormer, ProgressTrajectoryPlanner
from core.particles import (
    BPM_CENTERS,
    DUR_CENTERS,
    F_BPM,
    F_CC64,
    F_CC67,
    F_DUR,
    F_MICRO,
    F_PITCH,
    F_POS,
    F_TS,
    F_TYPE,
    F_VEL,
    F_VOICE,
    MICRO_CENTERS,
    N_BAR_TARGET,
    N_BPM,
    N_CC64,
    N_CC67,
    N_DUR,
    N_FIELDS,
    N_MICRO,
    N_PITCH,
    N_POS,
    N_TS,
    N_TYPE,
    N_VEL,
    N_VOICE,
    N_WAVE_AXES,
    T_BAR,
    T_BOS,
    T_EOS,
    T_NOTE,
    T_PAD,
    T_PEDAL,
)
from core.physics import AcousticWaveField
from core.wave_blocks import MusicalTimeGatedDeltaWave, ParticleAttentionBlock, RMSNorm

PRESETS = {
    "lite": dict(
        d_model=512, n_layers=12, n_heads=8, n_kv_heads=2, ffn_hidden=1344,
        max_seq_len=2048, global_layers=[11], local_layers=[3, 7],
    ),
    "base": dict(
        d_model=768, n_layers=16, n_heads=12, n_kv_heads=4, ffn_hidden=2048,
        max_seq_len=4096, global_layers=[7, 15], local_layers=[3, 11],
    ),
    "pro": dict(
        d_model=1024, n_layers=20, n_heads=16, n_kv_heads=4, ffn_hidden=2816,
        max_seq_len=8192, global_layers=[11, 19], local_layers=[3, 7, 15],
    ),
}


@dataclass
class ModelConfig:
    d_model: int = 768
    n_layers: int = 16
    n_heads: int = 12
    n_kv_heads: int = 4
    ffn_hidden: int = 2048
    max_seq_len: int = 4096
    global_layers: list[int] = field(default_factory=lambda: [7, 15])
    local_layers: list[int] = field(default_factory=lambda: [3, 11])
    window_size: int = 512
    chunk_size: int = 32
    d_head: int = 256
    d_t5: int = 1024
    clap_dim: int = 512
    n_queries: int = 16
    n_clap_slots: int = 4
    cond_drop_prob: float = 0.15
    dropout: float = 0.1

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_preset(cls, name: str, **overrides) -> ModelConfig:
        if name not in PRESETS:
            raise ValueError(f"unknown preset {name!r}; choose from {sorted(PRESETS)}")
        kw = dict(PRESETS[name])
        kw.update(overrides)
        return cls(**kw)


def _causal_hand_ema(is_hand: torch.Tensor, pitch: torch.Tensor, init_val: float, alpha: float = 0.75) -> torch.Tensor:
    """Strictly causal EMA over pitch using a parallel Hillis-Steele scan."""
    b, n = is_hand.shape
    a = torch.where(is_hand, torch.full((b, n), alpha, device=pitch.device, dtype=torch.float32),
                    torch.ones((b, n), device=pitch.device, dtype=torch.float32))
    bv = torch.where(is_hand, (1.0 - alpha) * pitch.float(), torch.zeros((b, n), device=pitch.device, dtype=torch.float32))
    # Inject init_val before step 0 so empty prefixes keep the natural hand position.
    bv[:, 0] = bv[:, 0] + a[:, 0] * init_val
    step = 1
    while step < n:
        bn = bv.clone()
        an = a.clone()
        bn[:, step:] = a[:, step:] * bv[:, :-step] + bv[:, step:]
        an[:, step:] = a[:, step:] * a[:, :-step]
        a, bv = an, bn
        step <<= 1
    return bv


class HarmonicHelixEmbedding(nn.Module):
    """Sum field embeddings with a pitch helix basis (chroma + fifths + register)."""

    def __init__(self, d_model: int):
        super().__init__()
        self.type_emb = nn.Embedding(N_TYPE, d_model)
        self.pos_emb = nn.Embedding(N_POS, d_model)
        self.micro_emb = nn.Embedding(N_MICRO, d_model)
        self.bpm_emb = nn.Embedding(N_BPM, d_model)
        self.ts_emb = nn.Embedding(N_TS, d_model)
        self.voice_emb = nn.Embedding(N_VOICE, d_model)
        self.pitch_emb = nn.Embedding(N_PITCH, d_model)
        self.vel_emb = nn.Embedding(N_VEL, d_model)
        self.dur_emb = nn.Embedding(N_DUR, d_model)
        self.cc64_emb = nn.Embedding(N_CC64, d_model)
        self.cc67_emb = nn.Embedding(N_CC67, d_model)

        p = torch.arange(N_PITCH, dtype=torch.float32)
        midi_p = p + 21.0
        helix = torch.stack([
            torch.cos(2 * math.pi * midi_p / 12.0),
            torch.sin(2 * math.pi * midi_p / 12.0),
            torch.cos(2 * math.pi * 7.0 * midi_p / 12.0),
            torch.sin(2 * math.pi * 7.0 * midi_p / 12.0),
            p / 87.0,
        ], dim=-1)  # [88, 5]
        self.register_buffer("helix_basis", helix, persistent=False)
        self.helix_proj = nn.Linear(5, d_model, bias=False)

    def forward(self, ev: torch.Tensor) -> torch.Tensor:
        et = ev[..., F_TYPE].long()
        is_note = (et == T_NOTE).unsqueeze(-1)
        is_bar = (et == T_BAR).unsqueeze(-1)
        is_bos = (et == T_BOS).unsqueeze(-1)

        pitch = ev[..., F_PITCH].clamp(0, N_PITCH - 1).long()
        x = self.type_emb(et)
        x = x + self.cc64_emb(ev[..., F_CC64].clamp(0, N_CC64 - 1).long())
        x = x + self.cc67_emb(ev[..., F_CC67].clamp(0, N_CC67 - 1).long())
        x = x + torch.where(
            (et == T_NOTE).unsqueeze(-1) | (et == T_PEDAL).unsqueeze(-1),
            self.pos_emb(ev[..., F_POS].clamp(0, N_POS - 1).long())
            + self.micro_emb(ev[..., F_MICRO].clamp(0, N_MICRO - 1).long()),
            torch.zeros_like(x),
        )
        x = x + torch.where(
            is_bar | is_bos,
            self.bpm_emb(ev[..., F_BPM].clamp(0, N_BPM - 1).long())
            + self.ts_emb(ev[..., F_TS].clamp(0, N_TS - 1).long()),
            torch.zeros_like(x),
        )
        # BOS carries key_id in F_PITCH and is_expressive in F_VOICE.
        x = x + torch.where(
            is_bos,
            self.pitch_emb(pitch) + self.voice_emb(ev[..., F_VOICE].clamp(0, N_VOICE - 1).long()),
            torch.zeros_like(x),
        )
        p_vec = self.pitch_emb(pitch) + self.helix_proj(self.helix_basis[pitch].to(self.helix_proj.weight.dtype))
        x = x + torch.where(
            is_note,
            p_vec
            + self.voice_emb(ev[..., F_VOICE].clamp(0, N_VOICE - 1).long())
            + self.vel_emb(ev[..., F_VEL].clamp(0, N_VEL - 1).long())
            + self.dur_emb(ev[..., F_DUR].clamp(0, N_DUR - 1).long()),
            torch.zeros_like(x),
        )
        return x


class WaveParticleCollapseHead(nn.Module):
    """Factorized intra-event head predicting step k+1 in physical causal order."""

    def __init__(self, d_model: int, d_head: int = 256):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(d_model, d_head), nn.SiLU(), nn.Linear(d_head, d_head), nn.SiLU())

        self.e_type = nn.Embedding(N_TYPE, d_head)
        self.e_pos = nn.Embedding(N_POS, d_head)
        self.e_bpm = nn.Embedding(N_BPM, d_head)
        self.e_ts = nn.Embedding(N_TS, d_head)
        self.e_micro = nn.Embedding(N_MICRO, d_head)
        self.e_voice = nn.Embedding(N_VOICE, d_head)
        self.e_pitch = nn.Embedding(N_PITCH, d_head)
        self.e_vel = nn.Embedding(N_VEL, d_head)
        self.e_dur = nn.Embedding(N_DUR, d_head)

        self.head_type = nn.Linear(d_head, N_TYPE)
        self.head_pos = nn.Linear(d_head, N_POS)
        self.head_bpm = nn.Linear(d_head, N_BPM)
        self.head_ts = nn.Linear(d_head, N_TS)
        self.head_micro = nn.Linear(d_head, N_MICRO)
        self.ac_pool = nn.Linear(5, d_head)
        self.head_voice = nn.Linear(d_head, N_VOICE)
        self.head_pitch = nn.Linear(d_head, N_PITCH)
        # Translation-equivariant 1D pitch-interval conv over 5-ch pre-strike physics (+/- 1 octave).
        self.phys_conv = nn.Conv1d(5, 1, kernel_size=25, padding=12)
        self.phys_gate = nn.Linear(d_head, 1)

        self.head_vel = nn.Linear(d_head, N_VEL)
        self.head_dur = nn.Linear(d_head, N_DUR)
        self.clash_proj = nn.Linear(2, d_head)
        self.head_cc64 = nn.Linear(d_head, N_CC64)
        self.head_cc67 = nn.Linear(d_head, N_CC67)

        self.next_bar_wave = nn.Linear(d_model, N_BAR_TARGET)

    def _pitch_logits(self, s: torch.Tensor, spatial_5ch: torch.Tensor) -> torch.Tensor:
        base = self.head_pitch(s)
        orig_shape = spatial_5ch.shape[:-2]
        conv_in = spatial_5ch.reshape(-1, 5, N_PITCH).to(self.phys_conv.weight.dtype)
        bias = self.phys_conv(conv_in).squeeze(1).view(*orig_shape, N_PITCH)
        gate = torch.sigmoid(self.phys_gate(s))
        return base + gate * bias.to(base.dtype)

    def forward_teacher(
        self,
        h: torch.Tensor,
        tgt: torch.Tensor,
        spatial_5ch: torch.Tensor,
        clash_feat: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Parallel teacher-forced logits for target events tgt = events[:, 1:]."""
        s = self.in_proj(h)
        type_logits = self.head_type(s)

        s = s + self.e_type(tgt[..., F_TYPE].clamp(0, N_TYPE - 1).long())
        pos_logits = self.head_pos(s)
        bpm_logits = self.head_bpm(s)
        ts_logits = self.head_ts(s)

        s = (
            s
            + self.e_pos(tgt[..., F_POS].clamp(0, N_POS - 1).long())
            + self.e_bpm(tgt[..., F_BPM].clamp(0, N_BPM - 1).long())
            + self.e_ts(tgt[..., F_TS].clamp(0, N_TS - 1).long())
        )
        micro_logits = self.head_micro(s)

        ac_sum = spatial_5ch.mean(dim=-1).to(s.dtype)
        s = s + self.e_micro(tgt[..., F_MICRO].clamp(0, N_MICRO - 1).long()) + self.ac_pool(ac_sum)
        voice_logits = self.head_voice(s)

        s = s + self.e_voice(tgt[..., F_VOICE].clamp(0, N_VOICE - 1).long())
        pitch_logits = self._pitch_logits(s, spatial_5ch)

        s = s + self.e_pitch(tgt[..., F_PITCH].clamp(0, N_PITCH - 1).long())
        vel_logits = self.head_vel(s)
        dur_logits = self.head_dur(s)

        s = (
            s
            + self.e_vel(tgt[..., F_VEL].clamp(0, N_VEL - 1).long())
            + self.e_dur(tgt[..., F_DUR].clamp(0, N_DUR - 1).long())
            + self.clash_proj(clash_feat.to(s.dtype))
        )
        cc64_logits = self.head_cc64(s)
        cc67_logits = self.head_cc67(s)

        return {
            "type": type_logits,
            "pos": pos_logits,
            "bpm": bpm_logits,
            "ts": ts_logits,
            "micro": micro_logits,
            "voice": voice_logits,
            "pitch": pitch_logits,
            "vel": vel_logits,
            "dur": dur_logits,
            "cc64": cc64_logits,
            "cc67": cc67_logits,
            "next_bar_wave": self.next_bar_wave(h),
        }


def _ordinal_ce(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, sigma: float = 0.7) -> torch.Tensor:
    """Cross-entropy with Gaussian ordinal label smoothing over adjacent bins."""
    if not mask.any():
        return logits.sum() * 0.0
    lg = logits[mask].float()
    tg = target[mask].long()
    c = lg.shape[-1]
    bins = torch.arange(c, device=lg.device, dtype=torch.float32).unsqueeze(0)
    dist = bins - tg.float().unsqueeze(-1)
    probs = torch.exp(-0.5 * (dist / sigma) ** 2)
    probs = probs / probs.sum(dim=-1, keepdim=True)
    log_p = F.log_softmax(lg, dim=-1)
    return -(probs * log_p).sum(dim=-1).mean()


def _masked_ce(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if not mask.any():
        return logits.sum() * 0.0
    return F.cross_entropy(logits[mask].float(), target[mask].long())


class NicoleModel(nn.Module):
    """Nicole LXM 1.0: 3:1 Gated-DeltaNet wave + GQA particle attention + 88-string physics."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.emb = HarmonicHelixEmbedding(cfg.d_model)
        self.physics = AcousticWaveField(cfg.d_model)
        self.emb_drop = nn.Dropout(cfg.dropout)

        self.qformer = MusicalIntentQFormer(
            d_model=cfg.d_model, d_t5=cfg.d_t5, clap_dim=cfg.clap_dim,
            n_queries=cfg.n_queries, n_clap_slots=cfg.n_clap_slots, dropout=cfg.dropout,
        )
        self.traj_planner = ProgressTrajectoryPlanner(cfg.d_model, n_axes=N_WAVE_AXES)

        self.layers = nn.ModuleList()
        self.layer_types: list[str] = []
        glob_set = set(cfg.global_layers)
        loc_set = set(cfg.local_layers)
        for i in range(cfg.n_layers):
            if i in glob_set:
                self.layers.append(
                    ParticleAttentionBlock(
                        cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.ffn_hidden,
                        is_global=True, window_size=cfg.window_size, dropout=cfg.dropout,
                    )
                )
                self.layer_types.append("global")
            elif i in loc_set:
                self.layers.append(
                    ParticleAttentionBlock(
                        cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.ffn_hidden,
                        is_global=False, window_size=cfg.window_size, dropout=cfg.dropout,
                    )
                )
                self.layer_types.append("local")
            else:
                self.layers.append(
                    MusicalTimeGatedDeltaWave(
                        cfg.d_model, cfg.n_heads, cfg.ffn_hidden,
                        dropout=cfg.dropout, chunk_size=cfg.chunk_size,
                    )
                )
                self.layer_types.append("wave")

        self.norm_f = RMSNorm(cfg.d_model)
        self.head = WaveParticleCollapseHead(cfg.d_model, cfg.d_head)
        self.gradient_checkpointing = False

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def encode_cond(
        self,
        t5: torch.Tensor,
        t5_mask: torch.Tensor,
        clap: torch.Tensor,
        drop_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.qformer(t5, t5_mask, clap, drop_mask=drop_mask)

    def forward(
        self,
        events: torch.Tensor,
        times_s: torch.Tensor,
        beats: torch.Tensor,
        wave_e: torch.Tensor,
        phi: torch.Tensor,
        t5: torch.Tensor,
        t5_mask: torch.Tensor,
        clap: torch.Tensor,
        null_mask: torch.Tensor | None = None,
        cond_drop: bool | None = None,
        traj_blend: float = 0.0,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, dict[str, torch.Tensor]]:
        """Full sequence forward pass returning teacher-forced logits for events[:, 1:]."""
        b, n, _ = events.shape
        if cond_drop is None:
            cond_drop = self.training
        drop_mask = None
        if cond_drop and self.cfg.cond_drop_prob > 0:
            drop_mask = torch.rand(b, device=events.device) < self.cfg.cond_drop_prob
        if null_mask is not None:
            drop_mask = null_mask if drop_mask is None else (drop_mask | null_mask)

        cond_kv = self.encode_cond(t5, t5_mask, clap, drop_mask=drop_mask)
        e_hat = self.traj_planner(cond_kv, phi)
        if traj_blend > 0.0:
            e_in = (1.0 - traj_blend) * wave_e.float() + traj_blend * e_hat
        else:
            e_in = wave_e.float()

        phys = self.physics.compute_sequence(events, times_s)
        x = self.emb_drop(self.emb(events) + phys["emb"])

        dtau = torch.cat([torch.zeros(b, 1, device=beats.device, dtype=beats.dtype),
                          (beats[:, 1:] - beats[:, :-1]).clamp(min=0.0)], dim=1)
        pitches = events[..., F_PITCH].clamp(0, N_PITCH - 1)
        is_bar = (events[..., F_TYPE] == T_BAR)

        for ltype, layer in zip(self.layer_types, self.layers):
            if ltype == "wave":
                if self.gradient_checkpointing and self.training:
                    x = checkpoint(layer, x, beats, times_s, dtau, e_in, None, use_reentrant=False)
                else:
                    x = layer(x, beats, times_s, dtau, e_in, cache=None)
            else:
                if self.gradient_checkpointing and self.training:
                    x = checkpoint(layer, x, beats, pitches, is_bar, e_in, cond_kv, None, use_reentrant=False)
                else:
                    x = layer(x, beats, pitches, is_bar, e_in, cond_kv, cache=None)

        h = self.norm_f(x)
        # Align h_k with target event e_{k+1}.
        h_pred = h[:, :-1]
        tgt = events[:, 1:]
        dt_next = (times_s[:, 1:] - times_s[:, :-1]).clamp(min=0.0)
        r_pre = self.physics.decay_pre_strike(
            phys["r_post"][:, :-1],
            phys["t_off"][:, :-1],
            times_s[:, :-1],
            dt_next,
            events[:, :-1, F_CC64],
        )

        # Strictly causal hand centroids from events[:, :-1].
        ev_prev = events[:, :-1]
        is_note_prev = (ev_prev[..., F_TYPE] == T_NOTE)
        hand_lh = _causal_hand_ema(is_note_prev & (ev_prev[..., F_VOICE] <= 1), ev_prev[..., F_PITCH], 27.0)
        hand_rh = _causal_hand_ema(is_note_prev & (ev_prev[..., F_VOICE] >= 2), ev_prev[..., F_PITCH], 47.0)
        spatial_5ch = self.physics.spatial_features(r_pre, hand_lh, hand_rh)

        # Roughness delta between newly struck target pitch and pre-strike ringing strings.
        rough_vec = torch.matmul(r_pre, self.physics.k_rough)
        tgt_p = tgt[..., F_PITCH].clamp(0, N_PITCH - 1).long()
        delta_r = torch.log1p(rough_vec.gather(-1, tgt_p.unsqueeze(-1)).squeeze(-1).clamp(min=0.0))
        r_tot = torch.log1p((r_pre * rough_vec).sum(dim=-1).clamp(min=0.0))
        clash_feat = torch.stack([r_tot, delta_r], dim=-1)

        logits = self.head.forward_teacher(h_pred, tgt, spatial_5ch, clash_feat)
        return logits, e_hat, phys

    def compute_loss(
        self,
        logits: dict[str, torch.Tensor],
        tgt: torch.Tensor,
        e_hat: torch.Tensor,
        wave_e: torch.Tensor,
        next_bar_target: torch.Tensor,
        bar_mask: torch.Tensor,
        has_text: torch.Tensor,
        is_expressive: torch.Tensor,
        stage2: bool = False,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        et = tgt[..., F_TYPE]
        valid = (et != T_PAD)
        is_note = (et == T_NOTE)
        is_bar = (et == T_BAR)
        is_pos = is_note | (et == T_PEDAL)
        is_ped = is_pos | is_bar
        is_micro = is_pos  # train on all pieces so quantized scores learn 0ms instead of noise

        l_type = _masked_ce(logits["type"], et, valid)
        l_pos = _masked_ce(logits["pos"], tgt[..., F_POS], is_pos)
        l_bpm = _ordinal_ce(logits["bpm"], tgt[..., F_BPM], is_bar)
        l_ts = _masked_ce(logits["ts"], tgt[..., F_TS], is_bar)
        l_micro = _ordinal_ce(logits["micro"], tgt[..., F_MICRO], is_micro)
        l_voice = _masked_ce(logits["voice"], tgt[..., F_VOICE], is_note)
        l_pitch = _masked_ce(logits["pitch"], tgt[..., F_PITCH], is_note)
        l_vel = _ordinal_ce(logits["vel"], tgt[..., F_VEL], is_note)
        l_dur = _ordinal_ce(logits["dur"], tgt[..., F_DUR], is_note)
        l_cc64 = _masked_ce(logits["cc64"], tgt[..., F_CC64], is_ped)
        l_cc67 = _masked_ce(logits["cc67"], tgt[..., F_CC67], is_ped)

        # Auxiliary next-bar wave prediction at BAR positions.
        bm = bar_mask[:, :-1].bool()
        if bm.any():
            l_aux = F.smooth_l1_loss(logits["next_bar_wave"][bm].float(), next_bar_target[:, :-1][bm].float())
        else:
            l_aux = l_type * 0.0

        # Trajectory planner loss on text-bearing sequences.
        tm = has_text.bool()
        if tm.any():
            l_traj_fit = F.l1_loss(e_hat[tm].float(), wave_e[tm].float())
            l_traj_sm = (e_hat[tm, 1:] - e_hat[tm, :-1]).abs().mean()
            l_traj = l_traj_fit + 0.1 * l_traj_sm
        else:
            l_traj = l_type * 0.0

        total = (
            1.0 * l_type
            + 1.0 * l_pos
            + 0.5 * l_bpm
            + 0.25 * l_ts
            + 0.25 * l_micro
            + 0.35 * l_voice
            + 1.5 * l_pitch
            + 0.4 * l_vel
            + 0.6 * l_dur
            + 0.6 * l_cc64
            + 0.2 * l_cc67
            + 0.15 * l_aux
            + (0.3 if stage2 else 0.05) * l_traj
        )
        parts = {
            "type": l_type.item(), "pos": l_pos.item(), "bpm": l_bpm.item(),
            "micro": l_micro.item(), "voice": l_voice.item(), "pitch": l_pitch.item(),
            "vel": l_vel.item(), "dur": l_dur.item(), "cc64": l_cc64.item(),
            "aux_wave": l_aux.item(), "traj": l_traj.item(),
        }
        return total, parts

    # ---- Incremental inference with batched CFG (row 0 = cond, row 1 = uncond) ----
    @torch.no_grad()
    def init_cache(
        self,
        bos_event: torch.Tensor,
        cond_kv: torch.Tensor,
        e0: torch.Tensor,
    ) -> tuple[torch.Tensor, dict]:
        """Prime cache with BOS event. bos_event: [B, 11], e0: [B, 10]."""
        b = bos_event.shape[0]
        device = bos_event.device
        ev = bos_event.unsqueeze(1)
        t0 = torch.zeros(b, 1, device=device, dtype=torch.float32)
        b0 = torch.zeros(b, 1, device=device, dtype=torch.float32)
        e_in = e0.unsqueeze(1).float()

        phys_state = self.physics.init_state(b, device)
        phys_emb, phys_state, _ = self.physics.step_state(bos_event, t0[:, 0], phys_state)
        x = self.emb(ev) + phys_emb.unsqueeze(1)

        layer_caches = [{} for _ in self.layers]
        dtau = torch.zeros(b, 1, device=device, dtype=torch.float32)
        pitches = ev[..., F_PITCH].clamp(0, N_PITCH - 1)
        is_bar = (ev[..., F_TYPE] == T_BAR)
        for ltype, layer, cache in zip(self.layer_types, self.layers, layer_caches):
            if ltype == "wave":
                x = layer.step_state(x, b0[:, 0], t0[:, 0], dtau[:, 0], e_in, cache)
            else:
                x = layer(x, b0, pitches, is_bar, e_in, cond_kv, cache=cache)

        h = self.norm_f(x[:, -1])
        return h, {
            "layers": layer_caches,
            "physics": phys_state,
            "cond_kv": cond_kv,
        }

    @torch.no_grad()
    def step_cache(
        self,
        event: torch.Tensor,
        beat: torch.Tensor,
        time_s: torch.Tensor,
        dtau: torch.Tensor,
        wave_e: torch.Tensor,
        cache: dict,
    ) -> torch.Tensor:
        """Advance cache by one particle event [B, 11]. Returns hidden state h [B, d_model]."""
        b = event.shape[0]
        ev = event.unsqueeze(1)
        e_in = wave_e.unsqueeze(1).float()
        phys_emb, new_phys, _ = self.physics.step_state(event, time_s, cache["physics"])
        cache["physics"] = new_phys
        x = self.emb(ev) + phys_emb.unsqueeze(1)

        pitches = ev[..., F_PITCH].clamp(0, N_PITCH - 1)
        is_bar = (ev[..., F_TYPE] == T_BAR)
        for ltype, layer, lc in zip(self.layer_types, self.layers, cache["layers"]):
            if ltype == "wave":
                x = layer.step_state(x, beat, time_s, dtau, e_in, lc)
            else:
                x = layer(x, beat.unsqueeze(1), pitches, is_bar, e_in, cache["cond_kv"], cache=lc)
        return self.norm_f(x[:, -1])

    @torch.no_grad()
    def sample_next_particle(
        self,
        h_pair: torch.Tensor,
        phys_state: dict[str, torch.Tensor],
        bar_t0: float,
        bar_bpm: float,
        bar_ts_id: int,
        prev_pos: int,
        prev_micro: int,
        prev_pitch: int,
        prev_type: int,
        bars_done: int,
        target_bars: int,
        guidance_scale: float,
        temperature: float,
        top_p: float,
        gen: torch.Generator,
        allow_eos: bool = False,
        expressive: bool = False,
        forced_ts: int | None = None,
        forced_bpm_bin: int | None = None,
    ) -> tuple[torch.Tensor, float]:
        """Collapse one next particle event using batched CFG (row 0 = cond, row 1 = uncond)."""
        device = h_pair.device

        def cfg_sample(logits_2: torch.Tensor, mask: torch.Tensor | None = None, g_override: float | None = None) -> int:
            g = guidance_scale if g_override is None else g_override
            lc, lu = logits_2[0].float(), logits_2[1].float()
            lg = lc if g == 1.0 else (lu + g * (lc - lu))
            if mask is not None:
                lg = lg.masked_fill(~mask, float("-inf"))
            lg = lg / max(temperature, 1e-5)
            probs = torch.softmax(lg, dim=-1)
            if top_p < 1.0:
                sp, si = torch.sort(probs, descending=True)
                drop = sp.cumsum(-1) - sp > top_p
                sp = sp.masked_fill(drop, 0.0)
                probs = torch.zeros_like(probs).scatter_(0, si, sp)
                probs = probs / probs.sum()
            if not torch.isfinite(probs).all() or probs.sum() <= 0:
                return int(torch.argmax(lg))
            return int(torch.multinomial(probs, 1, generator=gen))

        head = self.head
        s = head.in_proj(h_pair)

        # 1. Event type
        type_mask = torch.zeros(N_TYPE, dtype=torch.bool, device=device)
        if bars_done == 0 and prev_type == T_BOS:
            type_mask[T_BAR] = True
        else:
            type_mask[T_NOTE] = True
            type_mask[T_PEDAL] = True
            # Keep BAR open at target_bars so the caller stops cleanly instead of jamming notes at bar end.
            type_mask[T_BAR] = True
            if allow_eos or bars_done >= target_bars:
                type_mask[T_EOS] = True
        et = cfg_sample(head.head_type(s), type_mask)

        row = torch.zeros(N_FIELDS, dtype=torch.long, device=device)
        row[F_TYPE] = et
        if et == T_EOS:
            return row, float(phys_state["t_prev"][0].item())

        s = s + head.e_type(torch.tensor([et, et], device=device))

        # 2. Timing (pos, bpm, ts)
        max_pos = TS_TICKS[TIME_SIGNATURES[bar_ts_id]] - 1
        if et == T_BAR:
            ts_id = forced_ts if forced_ts is not None else cfg_sample(head.head_ts(s))
            bpm_b = forced_bpm_bin if forced_bpm_bin is not None else cfg_sample(head.head_bpm(s))
            pos = 0
            row[F_TS] = ts_id
            row[F_BPM] = bpm_b
            row[F_POS] = 0
            row[F_MICRO] = 15
            micro_b = 15
        else:
            ts_id = 0  # NOTE/PEDAL rows carry F_TS=0 during training
            bpm_b = 0
            pos_mask = torch.zeros(N_POS, dtype=torch.bool, device=device)
            lo_pos = max(0, min(max_pos, prev_pos if prev_type in (T_NOTE, T_PEDAL) else 0))
            if prev_type == T_NOTE and prev_pitch >= N_PITCH - 1 and lo_pos < max_pos:
                lo_pos += 1
            pos_mask[lo_pos:max_pos + 1] = True
            pos = cfg_sample(head.head_pos(s), pos_mask)
            row[F_POS] = pos

        s = (
            s
            + head.e_pos(torch.tensor([pos, pos], device=device))
            + head.e_bpm(torch.tensor([bpm_b, bpm_b], device=device))
            + head.e_ts(torch.tensor([ts_id, ts_id], device=device))
        )

        # 3. Micro timing (lock to 0ms when not expressive; lighter CFG when expressive)
        if et in (T_NOTE, T_PEDAL):
            if expressive:
                micro_mask = torch.ones(N_MICRO, dtype=torch.bool, device=device)
                if prev_type in (T_NOTE, T_PEDAL) and pos == prev_pos:
                    micro_mask[:prev_micro] = False
                    if not micro_mask.any():
                        micro_mask[prev_micro] = True
                micro_b = cfg_sample(head.head_micro(s), micro_mask, g_override=min(1.2, guidance_scale))
            else:
                micro_b = 15
            row[F_MICRO] = micro_b
        else:
            micro_b = 15

        # Pre-strike analytic decay to exact hammer instant.
        if et == T_BAR:
            cur_ts = TIME_SIGNATURES[bar_ts_id]
            num, den = (int(x) for x in cur_ts.split("/"))
            t_cur = bar_t0 + (num * 4.0 / den) * (60.0 / bar_bpm) if bars_done > 0 else 0.0
        else:
            t_cur = bar_t0 + (pos / 24.0) * (60.0 / bar_bpm) + float(MICRO_CENTERS[micro_b])
        t_prev = float(phys_state["t_prev"][0].item())
        t_cur = max(t_prev, t_cur)
        dt_next = torch.full((2,), t_cur - t_prev, device=device, dtype=torch.float32)

        r_pre = self.physics.decay_pre_strike(
            phys_state["r_post"], phys_state["t_off"], phys_state["t_prev"], dt_next, phys_state["cc64_prev"]
        )
        spatial_5ch = self.physics.spatial_features(r_pre, phys_state["hand_lh"], phys_state["hand_rh"])

        ac_sum = spatial_5ch.mean(dim=-1).to(s.dtype)
        s = s + head.e_micro(torch.tensor([micro_b, micro_b], device=device)) + head.ac_pool(ac_sum)

        # 4. Voice, pitch, velocity, duration
        if et == T_NOTE:
            voice = cfg_sample(head.head_voice(s))
            row[F_VOICE] = voice
            s = s + head.e_voice(torch.tensor([voice, voice], device=device))

            p_mask = torch.ones(N_PITCH, dtype=torch.bool, device=device)
            if prev_type == T_NOTE and pos == prev_pos and micro_b == prev_micro and prev_pitch + 1 < N_PITCH:
                p_mask[:prev_pitch + 1] = False
            pitch = cfg_sample(head._pitch_logits(s, spatial_5ch), p_mask)
            row[F_PITCH] = pitch
            s = s + head.e_pitch(torch.tensor([pitch, pitch], device=device))

            vel = cfg_sample(head.head_vel(s))
            dur = cfg_sample(head.head_dur(s))
            row[F_VEL] = vel
            row[F_DUR] = dur
        else:
            pitch, vel, dur = 0, 0, 0
            s = s + head.e_voice(torch.zeros(2, dtype=torch.long, device=device))
            s = s + head.e_pitch(torch.zeros(2, dtype=torch.long, device=device))

        # 5. Pedal state informed by exact harmonic roughness clash.
        rough_vec = torch.matmul(r_pre, self.physics.k_rough)
        delta_r = torch.log1p(rough_vec[:, pitch].clamp(min=0.0))
        r_tot = torch.log1p((r_pre * rough_vec).sum(dim=-1).clamp(min=0.0))
        clash_feat = torch.stack([r_tot, delta_r], dim=-1)
        s = (
            s
            + head.e_vel(torch.tensor([vel, vel], device=device))
            + head.e_dur(torch.tensor([dur, dur], device=device))
            + head.clash_proj(clash_feat.to(s.dtype))
        )
        cc64 = cfg_sample(head.head_cc64(s))
        cc67 = cfg_sample(head.head_cc67(s))
        row[F_CC64] = cc64
        row[F_CC67] = cc67
        return row, t_cur
