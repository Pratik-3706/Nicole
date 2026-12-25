"""Musical and physical metrics comparing generated piano pieces against validation references."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from core.common import id_to_key
from core.conditioning import encode_texts_offline
from core.particles import F_CC64, F_PITCH, F_POS, F_TYPE, F_VOICE, N_FIELDS, T_BAR, T_BOS, T_EOS, T_NOTE, T_PEDAL

MAJOR = {0, 2, 4, 5, 7, 9, 11}
MINOR = {0, 2, 3, 5, 7, 8, 10, 11}
NOTE_IDX = {n: i for i, n in enumerate(["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"])}
DEFAULT_PROMPTS = [
    "calm classical piano piece",
    "dark, emotional piano in a minor key, slow tempo",
    "happy upbeat pop piano",
    "relaxing romantic piano ballad",
    "fast energetic piano piece",
    "melancholic slow piano",
    "film piano music, epic, dramatic",
    "jazzy piano, relaxing",
]


def _pair_roughness(pitches: list[int]) -> float:
    if len(pitches) < 2:
        return 0.0
    p = np.asarray(pitches[:48], dtype=np.float32)
    diff = np.abs(p[:, None] - p[None, :])
    np.fill_diagonal(diff, 99.0)
    r = np.exp(-0.5 * ((diff - 1.1) / 0.8) ** 2) + 0.35 * np.exp(-0.5 * ((diff - 6.0) / 1.0) ** 2)
    return float(r.sum() / max(len(p), 1))


def stats_from_events(events: np.ndarray, key: str | None = None) -> dict:
    bars: list[list[tuple[int, int, int, int]]] = []
    cur: list[tuple[int, int, int, int]] | None = None
    pitches: list[int] = []
    ped_changes = 0
    prev_c64 = 0

    for row in events:
        et = int(row[F_TYPE])
        if et == T_BOS:
            if key is None:
                key = id_to_key(int(row[F_PITCH]))
        elif et == T_EOS:
            break
        elif et == T_BAR:
            if cur is not None:
                bars.append(cur)
            cur = []
        elif et in (T_NOTE, T_PEDAL):
            if cur is None:
                cur = []
            c64 = int(row[F_CC64])
            if c64 != prev_c64:
                ped_changes += 1
                prev_c64 = c64
            if et == T_NOTE:
                p = int(row[F_PITCH]) + 21
                pitches.append(p)
                cur.append((int(row[F_POS]), p, int(row[F_VOICE]), c64))
    if cur is not None:
        bars.append(cur)

    nb = max(len(bars), 1)
    notes_per_bar = [len(b) for b in bars]
    poly_vals, hand_viol, hand_tot, rough_vals = [], 0, 0, []
    bar_sigs = []
    for b in bars:
        by_pos: dict[int, list[tuple[int, int]]] = {}
        for pos, p, voice, _ in b:
            by_pos.setdefault(pos, []).append((p, voice))
        bar_sigs.append(tuple((pos, p) for pos, p, _, _ in b))
        rough_vals.append(_pair_roughness([p for _, p, _, _ in b]))
        for grp in by_pos.values():
            poly_vals.append(len(grp))
            lh = [p for p, v in grp if v <= 1]
            rh = [p for p, v in grp if v >= 2]
            if len(lh) >= 2:
                hand_tot += 1
                hand_viol += int(max(lh) - min(lh) > 12)
            if len(rh) >= 2:
                hand_tot += 1
                hand_viol += int(max(rh) - min(rh) > 12)

    out = {
        "bars": len(bars),
        "notes": len(pitches),
        "notes_per_bar": float(np.mean(notes_per_bar)) if notes_per_bar else 0.0,
        "empty_bars": float(np.mean([n == 0 for n in notes_per_bar])) if notes_per_bar else 1.0,
        "polyphony": float(np.mean(poly_vals)) if poly_vals else 0.0,
        "pedal_per_bar": ped_changes / nb,
        "pedal_roughness": float(np.mean(rough_vals)) if rough_vals else 0.0,
        "hand_span_violations": float(hand_viol / max(hand_tot, 1)),
        "repeat_bars": float(np.mean([bar_sigs[i] == bar_sigs[i - 1] for i in range(1, len(bar_sigs))])) if len(bar_sigs) > 1 else 0.0,
    }
    if pitches:
        pcs = np.bincount(np.asarray(pitches) % 12, minlength=12) / len(pitches)
        out["pc_entropy"] = float(-(pcs[pcs > 0] * np.log2(pcs[pcs > 0])).sum())
        out["pitch_span"] = int(max(pitches) - min(pitches))
        if key:
            root, mode = key.split()
            scale = {(NOTE_IDX[root] + s) % 12 for s in (MAJOR if mode == "major" else MINOR)}
            out["in_key"] = float(np.mean([p % 12 in scale for p in pitches]))
    return out


def summarize(rows: list[dict]) -> dict:
    keys = [
        "in_key", "notes_per_bar", "empty_bars", "polyphony", "pc_entropy",
        "pitch_span", "pedal_per_bar", "pedal_roughness", "hand_span_violations", "repeat_bars",
    ]
    out = {}
    for k in keys:
        v = [r[k] for r in rows if k in r]
        if v:
            out[k] = {"mean": round(float(np.mean(v)), 3), "std": round(float(np.std(v)), 3)}
    return out


def main():
    from pipeline.generate import generate_events, load_model

    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--n_ref", type=int, default=100)
    p.add_argument("--bars", type=int, default=8)
    p.add_argument("--prompts", nargs="*", default=DEFAULT_PROMPTS)
    p.add_argument("--guidance_scale", type=float, default=2.8)
    p.add_argument("--temperature", type=float, default=0.95)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    a = p.parse_args()

    dev = torch.device("cuda")
    state = json.loads((Path(a.ckpt) / "state.json").read_text())
    proc = Path(state["proc_dir"])
    info = json.loads((proc / "vocab_info.json").read_text())

    prompts = [a.prompts[i % len(a.prompts)] for i in range(a.n)]
    uniq = sorted(set(prompts))
    t5, t5m, clap = encode_texts_offline(
        uniq, t5_model_name=info.get("t5_model", "google/flan-t5-large"),
        clap_model_name=info.get("clap_model", "laion/clap-htsat-unfused"),
        max_len=int(info.get("t5_len", 64)),
    )
    idx_of = {u: i for i, u in enumerate(uniq)}
    model, _, _ = load_model(Path(a.ckpt), dev)

    rows, t0 = [], time.time()
    for i, pr in enumerate(prompts):
        j = idx_of[pr]
        ev, _ = generate_events(
            model, t5[j:j + 1], t5m[j:j + 1], clap[j:j + 1],
            bars=a.bars, guidance_scale=a.guidance_scale,
            temperature=a.temperature, top_p=a.top_p, seed=a.seed + i,
        )
        r = stats_from_events(ev)
        r["prompt"] = pr
        rows.append(r)

    val_idx = np.load(proc / "val_index.npy")
    val_ev = np.memmap(proc / "val_events.bin", dtype=np.int16, mode="r").reshape(-1, N_FIELDS)
    ref = []
    for off, length, *_ in val_idx[:a.n_ref]:
        ref.append(stats_from_events(val_ev[int(off):int(off + length)]))

    report = {
        "ckpt": a.ckpt,
        "n_generated": len(rows),
        "generated": summarize(rows),
        "real_val_reference": summarize(ref),
        "seconds": round(time.time() - t0, 1),
        "pieces": rows,
    }
    out = Path(a.out) if a.out else Path(a.ckpt) / "metrics.json"
    out.write_text(json.dumps(report, indent=1))
    print(f"{'metric':22s} {'generated':>18s} {'real (val)':>18s}")
    for k, r in report["real_val_reference"].items():
        g = report["generated"].get(k, {"mean": math.nan, "std": math.nan})
        print(f"{k:22s} {g['mean']:9.3f} +/- {g['std']:<6.3f} {r['mean']:9.3f} +/- {r['std']:<6.3f}")
    print(f"written {out}")


if __name__ == "__main__":
    main()
