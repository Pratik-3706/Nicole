"""Verification suite for Nicole LXM 1.0: equivalence, gradients, causality, overfit, VRAM."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from core.common import PREP, ROOT
from core.model import ModelConfig, NicoleModel
from core.particles import F_CC64, F_CC67, F_DUR, F_PITCH, F_TYPE, F_VEL, N_FIELDS, N_PITCH, T_NOTE, encode_score
from core.physics import AcousticWaveField
from core.wave_blocks import MusicalTimeGatedDeltaWave, chunk_gated_delta_wy

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULTS: dict = {}


def record(name: str, ok: bool, **info) -> None:
    RESULTS[name] = {"pass": bool(ok), **info}
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {json.dumps(info, default=str)}", flush=True)


def synthetic_batch(b: int = 2, n: int = 128, d_t5: int = 1024, t5_len: int = 16):
    g = torch.Generator(device=DEV).manual_seed(0)
    ev = torch.zeros(b, n, N_FIELDS, dtype=torch.long, device=DEV)
    ev[:, 0, F_TYPE] = 1  # BOS
    ev[:, 1::16, F_TYPE] = 2  # BAR
    mask_note = ev[:, :, F_TYPE] == 0
    ev[:, :, F_TYPE] = torch.where(mask_note, torch.full_like(ev[:, :, F_TYPE], T_NOTE), ev[:, :, F_TYPE])
    ev[:, :, 1] = torch.arange(n, device=DEV).unsqueeze(0) % 96
    ev[:, :, 2] = torch.randint(0, 31, (b, n), generator=g, device=DEV)
    ev[:, :, 3] = torch.randint(0, 64, (b, n), generator=g, device=DEV)
    ev[:, :, 4] = 0
    ev[:, :, 5] = torch.randint(0, 4, (b, n), generator=g, device=DEV)
    ev[:, :, F_PITCH] = torch.randint(12, 72, (b, n), generator=g, device=DEV)
    ev[:, :, F_VEL] = torch.randint(8, 28, (b, n), generator=g, device=DEV)
    ev[:, :, F_DUR] = torch.randint(4, 20, (b, n), generator=g, device=DEV)
    ev[:, :, F_CC64] = torch.randint(0, 5, (b, n), generator=g, device=DEV)
    ev[:, :, F_CC67] = torch.randint(0, 2, (b, n), generator=g, device=DEV)

    dt = torch.rand(b, n, generator=g, device=DEV) * 0.25
    dt[:, 0] = 0.0
    times_s = torch.cumsum(dt, dim=1)
    beats = times_s * 2.0
    wave_e = torch.rand(b, n, 10, generator=g, device=DEV)
    nbt = torch.rand(b, n, 22, generator=g, device=DEV)
    bm = ev[:, :, F_TYPE] == 2
    phi = torch.linspace(0.0, 1.0, n, device=DEV).unsqueeze(0).expand(b, -1)
    t5 = torch.randn(b, t5_len, d_t5, generator=g, device=DEV)
    t5m = torch.ones(b, t5_len, dtype=torch.bool, device=DEV)
    clap = torch.nn.functional.normalize(torch.randn(b, 512, generator=g, device=DEV), dim=-1)
    has_text = torch.ones(b, dtype=torch.bool, device=DEV)
    is_expr = torch.ones(b, dtype=torch.bool, device=DEV)
    return ev, times_s, beats, wave_e, nbt, bm, phi, t5, t5m, clap, has_text, is_expr


def audit_equivalences() -> None:
    # 1) Physics parallel scan vs sequential single-step updater
    phys = AcousticWaveField(d_out=64).to(DEV).eval()
    ev, times_s, beats, *_ = synthetic_batch(b=2, n=96)
    with torch.no_grad():
        par = phys.compute_sequence(ev, times_s)
        state = phys.init_state(2, DEV)
        seq_embs = []
        for t in range(ev.shape[1]):
            emb, state, _ = phys.step_state(ev[:, t], times_s[:, t], state)
            seq_embs.append(emb)
        seq_embs = torch.stack(seq_embs, dim=1)
        phys_err = float((par["emb"] - seq_embs).abs().max().item())

    # 2) Chunkwise WY Gated-DeltaNet vs sequential single-step recurrence
    torch.manual_seed(0)
    b, h, n, d = 2, 4, 137, 32
    q = torch.nn.functional.normalize(torch.randn(b, h, n, d, device=DEV), dim=-1)
    k = torch.nn.functional.normalize(torch.randn(b, h, n, d, device=DEV), dim=-1)
    v = torch.randn(b, h, n, d, device=DEV)
    g = -torch.rand(b, h, n, device=DEV) * 0.3
    beta = torch.sigmoid(torch.randn(b, h, n, device=DEV))

    out_wy, st_wy = chunk_gated_delta_wy(q, k, v, g, beta, chunk_size=32)
    state = torch.zeros(b, h, d, d, device=DEV, dtype=torch.float32)
    seq_o = []
    for t in range(n):
        alpha = torch.exp(g[:, :, t]).unsqueeze(-1).unsqueeze(-1)
        kf = k[:, :, t]
        qf = q[:, :, t]
        vf = v[:, :, t]
        bt = beta[:, :, t].unsqueeze(-1)
        sk = torch.matmul(state, kf.unsqueeze(-1)).squeeze(-1)
        u = bt * (vf - alpha.squeeze(-1) * sk)
        state = alpha * state + torch.matmul(u.unsqueeze(-1), kf.unsqueeze(-2))
        seq_o.append(torch.matmul(state, qf.unsqueeze(-1)).squeeze(-1))
    out_seq = torch.stack(seq_o, dim=2)
    wy_err = float((out_wy - out_seq).abs().max().item())
    st_err = float((st_wy - state).abs().max().item())

    ok = phys_err < 1e-4 and wy_err < 1e-4 and st_err < 1e-4
    record("0_equivalences", ok, physics_max_err=phys_err, wy_out_max_err=wy_err, wy_state_max_err=st_err)


def audit_gradients(preset: str) -> None:
    cfg = ModelConfig.from_preset(preset, max_seq_len=256)
    model = NicoleModel(cfg).to(DEV)
    model.train()
    ev, ts, bs, we, nbt, bm, phi, t5, t5m, clap, ht, ie = synthetic_batch(b=2, n=128, d_t5=cfg.d_t5)
    logits, e_hat, _ = model(ev, ts, bs, we, phi, t5, t5m, clap, cond_drop=True, traj_blend=0.5)
    loss, parts = model.compute_loss(logits, ev[:, 1:], e_hat, we, nbt, bm, ht, ie, stage2=True)
    loss.backward()

    checked = {
        "emb.pitch_emb.weight": model.emb.pitch_emb.weight.grad,
        "physics.out_proj.weight": model.physics.out_proj.weight.grad,
        "qformer.t5_proj.weight": model.qformer.t5_proj.weight.grad,
        "traj_planner.head.2.weight": model.traj_planner.head[2].weight.grad,
        "layers.0.g_proj.bias": model.layers[0].g_proj.bias.grad,
        "head.phys_conv.weight": model.head.phys_conv.weight.grad,
        "head.head_pitch.weight": model.head.head_pitch.weight.grad,
    }
    info, ok = {}, True
    for k, gr in checked.items():
        if gr is None:
            info[k] = "NO GRAD"
            ok = False
        else:
            fin = bool(torch.isfinite(gr).all())
            nrm = float(gr.float().norm().item())
            info[k] = {"norm": round(nrm, 6), "finite": fin}
            ok &= fin and nrm > 0.0
    record("1_gradient_flow", ok, loss=round(loss.item(), 4), parts=parts, grads=info)


@torch.no_grad()
def audit_causal(preset: str) -> None:
    cfg = ModelConfig.from_preset(preset, max_seq_len=256)
    model = NicoleModel(cfg).to(DEV).eval()
    ev, ts, bs, we, _, _, phi, t5, t5m, clap, _, _ = synthetic_batch(b=2, n=128, d_t5=cfg.d_t5)
    worst, ok = 0.0, True
    for t in (2, 31, 63, 95):
        ev2 = ev.clone()
        ev2[:, t + 1, F_PITCH] = (ev2[:, t + 1, F_PITCH] + 7) % N_PITCH
        ev2[:, t + 1, F_VEL] = (ev2[:, t + 1, F_VEL] + 5) % 32
        la, _, _ = model(ev, ts, bs, we, phi, t5, t5m, clap, cond_drop=False)
        lb, _, _ = model(ev2, ts, bs, we, phi, t5, t5m, clap, cond_drop=False)
        # h_pred[:, :t] predicts events[:, 1:t+1], which only see events[:, :t+1].
        before = float((la["pitch"][:, :t] - lb["pitch"][:, :t]).abs().max().item())
        after = float((la["pitch"][:, t + 1:] - lb["pitch"][:, t + 1:]).abs().max().item())
        worst = max(worst, before)
        ok &= (before == 0.0) and (after > 0.0)
        print(f"   t={t}: max|dlogits| before={before:.3e}, after={after:.3e}")
    record("2_causal_masking", ok, max_abs_change_before_t=worst)


def audit_overfit_and_gen(preset: str, steps: int = 80) -> None:
    cfg = ModelConfig.from_preset(preset, max_seq_len=192, dropout=0.0, cond_drop_prob=0.0)
    model = NicoleModel(cfg).to(DEV).train()
    ev, ts, bs, we, nbt, bm, phi, t5, t5m, clap, ht, ie = synthetic_batch(b=2, n=128, d_t5=cfg.d_t5)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    losses = []
    for s in range(steps):
        logits, e_hat, _ = model(ev, ts, bs, we, phi, t5, t5m, clap, cond_drop=False)
        loss, _ = model.compute_loss(logits, ev[:, 1:], e_hat, we, nbt, bm, ht, ie)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.item()))
    ok = all(math.isfinite(x) for x in losses) and losses[-1] < 0.35 * losses[0]
    record("3_overfit_sanity", ok, initial=round(losses[0], 4), final=round(losses[-1], 4), steps=steps)

    # Incremental cache sampling smoke test
    from pipeline.generate import generate_events
    from core.particles import decode_particles

    model.eval()
    gen_ev, _ = generate_events(model, t5[:1], t5m[:1], clap[:1], bars=2, max_events=96, seed=7)
    sc = decode_particles(gen_ev)
    gen_ok = len(sc.tracks) == 1 and sc.tracks[0].program == 0 and len(gen_ev) > 4
    record("4_cache_generation", gen_ok, events=len(gen_ev), notes=len(sc.tracks[0].notes))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--preset", choices=["lite", "base", "pro"], default="lite")
    p.add_argument("--overfit_steps", type=int, default=80)
    a = p.parse_args()

    for fn, args in [
        (audit_equivalences, ()),
        (audit_gradients, (a.preset,)),
        (audit_causal, (a.preset,)),
        (audit_overfit_and_gen, (a.preset, a.overfit_steps)),
    ]:
        try:
            fn(*args)
        except Exception as e:
            traceback.print_exc()
            record(fn.__name__, False, error=f"{type(e).__name__}: {e}")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    rp = ROOT / "runs" / "verify_v1_report.json"
    rp.parent.mkdir(exist_ok=True)
    rp.write_text(json.dumps(RESULTS, indent=1, default=str))
    failed = [k for k, v in RESULTS.items() if not v["pass"]]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} audits passed" + (f"; FAILED: {failed}" if failed else ""))
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
