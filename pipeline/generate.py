"""Single-pass continuous generation of solo piano MIDI and WAV from text prompts."""
from __future__ import annotations

import argparse
import contextlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from core.common import ROOT, TIME_SIGNATURES, TOOLS, TS_TO_ID, key_to_id
from core.conditioning import encode_texts_offline
from core.model import PRESETS, ModelConfig, NicoleModel
from core.particles import (
    F_BPM,
    F_MICRO,
    F_PITCH,
    F_POS,
    F_TS,
    F_TYPE,
    F_VOICE,
    T_BAR,
    T_BOS,
    T_EOS,
    T_NOTE,
    bin_to_bpm,
    bpm_to_bin,
    decode_particles,
)

SOUNDFONTS = {
    "musescore": TOOLS / "soundfonts" / "MuseScore_General_Full.sf2",
    "fluidr3": TOOLS / "soundfonts" / "FluidR3_GM.sf2",
}


_WAVE_PRESETS = {
    # [density, vel_mean, vel_spread, pitch_centroid, pitch_spread, pedal, roughness, tension, legato, tempo]
    "neutral":  [0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50],
    "calm":     [0.25, 0.32, 0.30, 0.48, 0.40, 0.70, 0.15, 0.15, 0.80, 0.35],
    "dramatic": [0.75, 0.80, 0.65, 0.45, 0.80, 0.65, 0.45, 0.55, 0.60, 0.65],
}


def _build_wave_trajectory(preset: str, bars: int, device: torch.device) -> torch.Tensor:
    n = max(2, bars)
    if preset == "arc":
        a = torch.tensor(_WAVE_PRESETS["calm"], device=device, dtype=torch.float32)
        b = torch.tensor(_WAVE_PRESETS["dramatic"], device=device, dtype=torch.float32)
        t = torch.linspace(0.0, 1.0, n, device=device).unsqueeze(-1)
        return a + (b - a) * t
    vec = _WAVE_PRESETS.get(preset, _WAVE_PRESETS["neutral"])
    return torch.tensor(vec, device=device, dtype=torch.float32).unsqueeze(0).expand(n, -1).contiguous()


def infer_config_from_state_dict(sd: dict[str, torch.Tensor]) -> ModelConfig:
    d_model = int(sd["emb.type_emb.weight"].shape[1])
    d_t5 = int(sd["qformer.t5_proj.weight"].shape[1])
    clap_dim = int(sd["qformer.null_clap"].shape[0])
    n_queries = int(sd["qformer.queries"].shape[1])
    n_clap_slots = int(sd["qformer.null_slots"].shape[1]) - n_queries
    ffn_hidden = int(sd["layers.0.ffn.w_gate.weight"].shape[0])
    n_heads = int(sd["layers.0.g_proj.bias"].shape[0])
    head_dim = d_model // n_heads
    d_head = int(sd["head.in_proj.0.weight"].shape[0])

    layer_ids = sorted({int(k.split(".")[1]) for k in sd if k.startswith("layers.")})
    n_layers = len(layer_ids)
    part_ids = sorted({int(k.split(".")[1]) for k in sd if k.startswith("layers.") and ".q_proj." in k})
    n_kv_heads = int(sd[f"layers.{part_ids[0]}.k_proj.weight"].shape[0]) // head_dim if part_ids else n_heads

    matched = next((v for v in PRESETS.values() if v["n_layers"] == n_layers and v["d_model"] == d_model), None)
    if matched is not None:
        global_layers = list(matched["global_layers"])
        local_layers = list(matched["local_layers"])
        max_seq_len = int(matched["max_seq_len"])
    else:
        global_layers = [part_ids[-1]] if part_ids else []
        local_layers = part_ids[:-1]
        max_seq_len = 4096

    return ModelConfig(
        d_model=d_model, n_layers=n_layers, n_heads=n_heads, n_kv_heads=n_kv_heads,
        ffn_hidden=ffn_hidden, max_seq_len=max_seq_len,
        global_layers=global_layers, local_layers=local_layers,
        d_head=d_head, d_t5=d_t5, clap_dim=clap_dim,
        n_queries=n_queries, n_clap_slots=n_clap_slots,
    )


def load_model(ckpt: Path, dev):
    from safetensors.torch import load_file

    weights_path = ckpt if ckpt.is_file() else (ckpt / "model.safetensors")
    state_path = (ckpt.parent if ckpt.is_file() else ckpt) / "state.json"
    sd = load_file(str(weights_path))
    if state_path.exists():
        state = json.loads(state_path.read_text())
        cfg = ModelConfig(**state["model_config"])
    else:
        state = {}
        cfg = infer_config_from_state_dict(sd)
    model = NicoleModel(cfg)
    model.load_state_dict(sd)
    return model.to(dev).eval(), cfg, state


def trim_tail(wav: Path, threshold: float = 1e-3, keep_s: float = 0.75) -> None:
    import soundfile as sf

    audio, sr = sf.read(str(wav), always_2d=True)
    loud = np.flatnonzero(np.abs(audio).max(axis=1) > threshold)
    if len(loud) == 0:
        raise RuntimeError(f"rendered audio is silent: {wav}")
    end = min(len(audio), int(loud[-1] + keep_s * sr))
    if end < len(audio):
        sf.write(str(wav), audio[:end], sr, subtype="PCM_16")


def render_wav(mid: Path, wav: Path, sf2: Path, sample_rate: int = 44100) -> None:
    exe = shutil.which("fluidsynth") or str(TOOLS / "fluidsynth" / "bin" / "fluidsynth.exe")
    if not Path(exe).exists() and shutil.which(exe) is None:
        raise FileNotFoundError(f"FluidSynth not found (checked PATH and {exe})")
    if not sf2.exists():
        raise FileNotFoundError(f"SoundFont not found: {sf2}")
    cmd = [exe, "-ni", "-q", "-g", "0.7", "-r", str(sample_rate), "-F", str(wav), str(sf2), str(mid)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not wav.exists() or wav.stat().st_size < 1000:
        raise RuntimeError(f"FluidSynth failed (rc={r.returncode}): {r.stderr[-2000:]}")
    trim_tail(wav)


@torch.no_grad()
def generate_events(
    model: NicoleModel,
    t5: torch.Tensor | None = None,
    t5_mask: torch.Tensor | None = None,
    clap: torch.Tensor | None = None,
    bars: int = 16,
    key: str | None = None,
    ts: str | None = None,
    bpm: float | None = None,
    guidance_scale: float = 2.8,
    temperature: float = 0.95,
    top_p: float = 0.95,
    max_events: int = 2048,
    seed: int = 0,
    expressive: bool = False,
    uncond: bool = False,
    wave_preset: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a single continuous piano particle stream with trajectory planning."""
    dev = next(model.parameters()).device
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_ctx = torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()

    with amp_ctx:
        if uncond or t5 is None or t5_mask is None or clap is None:
            cond_kv = model.qformer.null_slots.expand(2, -1, -1).to(dev)
            e_traj = _build_wave_trajectory(wave_preset or "neutral", bars, dev)
            e_uncond = e_traj
            guidance_scale = 1.0
        else:
            # Row 0 = conditioned, row 1 = unconditional for batched CFG.
            drop = torch.tensor([False, True], device=dev)
            cond_kv = model.encode_cond(
                t5.to(dev).repeat(2, 1, 1),
                t5_mask.to(dev).repeat(2, 1),
                clap.to(dev).repeat(2, 1),
                drop_mask=drop,
            )
            if wave_preset is not None:
                e_traj = _build_wave_trajectory(wave_preset, bars, dev)
            else:
                phi_grid = torch.linspace(0.0, 1.0, max(2, bars), device=dev).unsqueeze(0)
                e_traj = model.traj_planner(cond_kv[:1], phi_grid)[0]  # [bars, 10]
            e_uncond = torch.full_like(e_traj, 0.5)

        kid = key_to_id(key)
        init_ts_id = TS_TO_ID[ts] if ts in TS_TO_ID else 0
        init_bpm_bin = bpm_to_bin(bpm) if bpm is not None else bpm_to_bin(100.0)
        bos = torch.tensor(
            [T_BOS, 0, 15, init_bpm_bin, init_ts_id, int(expressive), kid, 0, 0, 0, 0],
            dtype=torch.long, device=dev,
        )
        e0_pair = torch.stack([e_traj[0], e_uncond[0]], dim=0)
        h_pair, cache = model.init_cache(bos.unsqueeze(0).expand(2, -1), cond_kv, e0_pair)

        events = [bos.cpu().numpy().astype(np.int16)]
        bars_done = 0
        bar_t0, bar_beat0 = 0.0, 0.0
        bar_bpm = bin_to_bpm(init_bpm_bin)
        bar_ts_id = init_ts_id
        prev_pos, prev_micro, prev_pitch, prev_type = 0, 15, 0, T_BOS
        prev_beat = 0.0

        for _ in range(max_events - 1):
            row, t_cur = model.sample_next_particle(
                h_pair=h_pair,
                phys_state=cache["physics"],
                bar_t0=bar_t0,
                bar_bpm=bar_bpm,
                bar_ts_id=bar_ts_id,
                prev_pos=prev_pos,
                prev_micro=prev_micro,
                prev_pitch=prev_pitch,
                prev_type=prev_type,
                bars_done=bars_done,
                target_bars=bars,
                guidance_scale=guidance_scale,
                temperature=temperature,
                top_p=top_p,
                gen=gen,
                expressive=expressive,
                forced_ts=TS_TO_ID[ts] if (ts in TS_TO_ID and bars_done == 0) else None,
                forced_bpm_bin=bpm_to_bin(bpm) if (bpm is not None and bars_done == 0) else None,
            )
            et = int(row[F_TYPE].item())
            if et == T_EOS or (et == T_BAR and bars_done >= bars):
                events.append(row.cpu().numpy().astype(np.int16) if et == T_EOS else np.array([T_EOS] + [0] * 10, dtype=np.int16))
                break
            events.append(row.cpu().numpy().astype(np.int16))

            if et == T_BAR:
                if bars_done > 0:
                    num, den = (int(x) for x in TIME_SIGNATURES[bar_ts_id].split("/"))
                    bar_beats = num * 4.0 / den
                    bar_t0 += bar_beats * (60.0 / bar_bpm)
                    bar_beat0 += bar_beats
                bar_ts_id = int(row[F_TS].item())
                bar_bpm = bin_to_bpm(int(row[F_BPM].item()))
                bars_done += 1
                cur_beat = bar_beat0
                prev_pos, prev_micro, prev_pitch = 0, 15, 0
            else:
                prev_pos = int(row[F_POS].item())
                prev_micro = int(row[F_MICRO].item())
                if et == T_NOTE:
                    prev_pitch = int(row[F_PITCH].item())
                cur_beat = bar_beat0 + prev_pos / 24.0
            prev_type = et

            dtau = max(0.0, cur_beat - prev_beat)
            prev_beat = cur_beat
            bi_next = max(0, min(bars - 1, bars_done - 1 if bars_done > 0 else 0))
            e_pair = torch.stack([e_traj[bi_next], e_uncond[bi_next]], dim=0)
            h_pair = model.step_cache(
                row.unsqueeze(0).expand(2, -1),
                torch.full((2,), cur_beat, device=dev, dtype=torch.float32),
                torch.full((2,), t_cur, device=dev, dtype=torch.float32),
                torch.full((2,), dtau, device=dev, dtype=torch.float32),
                e_pair,
                cache,
            )

    return np.stack(events, axis=0), e_traj.cpu().numpy()


def run(a) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available")
    if not a.uncond and not a.text:
        raise ValueError("pass --text or --uncond")
    dev = torch.device("cuda")
    ckpt_path = Path(a.ckpt)
    state_path = (ckpt_path.parent if ckpt_path.is_file() else ckpt_path) / "state.json"
    ck_state = json.loads(state_path.read_text()) if state_path.exists() else {}

    proc_val = a.proc or ck_state.get("proc_dir")
    info_path = Path(proc_val) / "vocab_info.json" if proc_val else None
    info = json.loads(info_path.read_text()) if (info_path is not None and info_path.exists()) else {}

    if a.uncond:
        t5 = t5_mask = clap = None
    else:
        t5, t5_mask, clap = encode_texts_offline(
            [a.text],
            t5_model_name=info.get("t5_model", "google/flan-t5-large"),
            clap_model_name=info.get("clap_model", "laion/clap-htsat-unfused"),
            max_len=int(info.get("t5_len", 64)),
            batch_size=1,
        )
    model, cfg, _ = load_model(ckpt_path, dev)
    print(f"[model] loaded {model.num_params() / 1e6:.2f}M params ({cfg.n_layers}L, d={cfg.d_model})", flush=True)

    t0 = time.time()
    events, traj = generate_events(
        model, t5, t5_mask, clap,
        bars=a.bars, key=a.key, ts=a.time_signature, bpm=a.bpm,
        guidance_scale=a.guidance_scale, temperature=a.temperature,
        top_p=a.top_p, max_events=a.max_events, seed=a.seed,
        expressive=a.expressive, uncond=a.uncond, wave_preset=a.wave,
    )
    gen_s = time.time() - t0

    score = decode_particles(events)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    mid, wav = out.with_suffix(".mid"), out.with_suffix(".wav")
    score.dump_midi(str(mid))

    sf2 = Path(a.sf2) if a.sf2 else SOUNDFONTS[a.soundfont]
    render_wav(mid, wav, sf2)

    import soundfile as sf
    from symusic import Score
    from eval.metrics import stats_from_events

    audio, sr = sf.read(str(wav))
    back = Score(str(mid))
    metrics = stats_from_events(events, key=a.key)
    rep = {
        "text": a.text,
        "uncond": bool(a.uncond),
        "wave": a.wave,
        "ckpt": str(a.ckpt),
        "bars_requested": a.bars,
        "events": int(len(events)),
        "generation_seconds": round(gen_s, 2),
        "midi_path": str(mid),
        "wav_path": str(wav),
        "midi_notes": int(len(back.tracks[0].notes)) if back.tracks else 0,
        "midi_duration_s": float(back.to("second").end()),
        "wav_duration_s": len(audio) / sr,
        "wav_rms": float(np.sqrt(np.mean(np.square(audio)))) if len(audio) else 0.0,
        "metrics": metrics,
        "trajectory_start": [round(float(x), 3) for x in traj[0]],
        "trajectory_end": [round(float(x), 3) for x in traj[-1]],
    }
    out.with_suffix(".json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1), flush=True)
    return rep


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--text", default=None)
    p.add_argument("--uncond", action="store_true")
    p.add_argument("--wave", choices=sorted(_WAVE_PRESETS) + ["arc"], default=None)
    p.add_argument("--out", default=str(ROOT / "outputs" / "sample"))
    p.add_argument("--proc", default=None)
    p.add_argument("--soundfont", choices=sorted(SOUNDFONTS), default="musescore")
    p.add_argument("--sf2", default=None)
    p.add_argument("--bars", type=int, default=16)
    p.add_argument("--max_events", type=int, default=2048)
    p.add_argument("--guidance_scale", type=float, default=2.8)
    p.add_argument("--temperature", type=float, default=0.95)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--key", default=None)
    p.add_argument("--time_signature", default=None, choices=TIME_SIGNATURES)
    p.add_argument("--bpm", type=float, default=None)
    p.add_argument("--expressive", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    return p


if __name__ == "__main__":
    run(build_argparser().parse_args())
