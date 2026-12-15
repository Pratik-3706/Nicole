"""Musical evaluation for the piano profile: generated pieces vs real held-out pieces.

For each generated piece (model picks KEY/TS/TEMPO itself unless pinned) and for the opening
bars of real validation pieces, the same statistics are computed from the base REMI tokens:

  in_key        fraction of notes whose pitch class is in the KEY token's scale
                (major scale; minor = natural + harmonic minor)
  notes_per_bar mean note onsets per bar
  empty_bars    fraction of bars with no note
  polyphony     mean notes per onset position (chord thickness)
  pc_entropy    entropy (bits) of the pitch-class histogram (0 = one note, 3.58 = all 12 equally)
  pitch_span    highest minus lowest pitch (semitones)
  pedal_per_bar sustain-pedal presses per bar
  repeat_bars   fraction of bars that exactly repeat the previous bar (loop indicator)

Generation failures (no bar completed within the token budget) are counted, not hidden.

Usage: python piano_eval.py --ckpt runs/piano/stage2/ckpt_ep000 --n 20
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from common import MetaVocab, load_tokenizer

MAJOR = {0, 2, 4, 5, 7, 9, 11}
MINOR = {0, 2, 3, 5, 7, 8, 10, 11}
NOTE_IDX = {n: i for i, n in enumerate(["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"])}
DEFAULT_PROMPTS = ["calm classical piano piece", "dark, emotional piano in a minor key, slow tempo",
                   "happy upbeat pop piano", "relaxing romantic piano ballad", "fast energetic piano piece",
                   "melancholic slow piano", "film piano music, epic, dramatic", "jazzy piano, relaxing"]


def bars_from_tokens(tokens: list[str]) -> list[list[str]]:
    bars, cur = [], None
    for t in tokens:
        if t == "Bar_None":
            if cur is not None:
                bars.append(cur)
            cur = []
        elif cur is not None:
            cur.append(t)
    if cur:
        bars.append(cur)
    return bars


def stats(tokens: list[str], key: str | None) -> dict:
    bars = bars_from_tokens(tokens)
    pitches, onsets_per_pos, notes_per_bar, pedals = [], [], [], 0
    for b in bars:
        n_bar, cur = 0, 0
        for t in b:
            if t.startswith("Position_"):
                if cur:
                    onsets_per_pos.append(cur)
                cur = 0
            elif t.startswith("Pitch_"):
                p = int(t.split("_")[1])
                pitches.append(p)
                n_bar += 1
                cur += 1
            elif t.startswith("Pedal_"):
                pedals += 1
        if cur:
            onsets_per_pos.append(cur)
        notes_per_bar.append(n_bar)
    nb = max(len(bars), 1)
    out = {"bars": len(bars), "notes": len(pitches),
           "notes_per_bar": float(np.mean(notes_per_bar)) if notes_per_bar else 0.0,
           "empty_bars": float(np.mean([n == 0 for n in notes_per_bar])) if notes_per_bar else 1.0,
           "polyphony": float(np.mean(onsets_per_pos)) if onsets_per_pos else 0.0,
           "pedal_per_bar": pedals / nb,
           "repeat_bars": float(np.mean([bars[i] == bars[i - 1] for i in range(1, len(bars))])) if len(bars) > 1 else 0.0}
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
    keys = ["in_key", "notes_per_bar", "empty_bars", "polyphony", "pc_entropy", "pitch_span", "pedal_per_bar", "repeat_bars"]
    out = {}
    for k in keys:
        v = [r[k] for r in rows if k in r]
        if v:
            out[k] = {"mean": round(float(np.mean(v)), 3), "std": round(float(np.std(v)), 3)}
    return out


def real_reference(proc: Path, table, mv, n: int, n_bars: int) -> list[dict]:
    idx = np.load(proc / "val_index.npy")
    toks = np.memmap(proc / "val_tokens.bin", dtype=np.uint16, mode="r")
    rows = []
    for off, length, meta_len, *_ in idx[:n]:
        seq = toks[int(off):int(off + length)]
        key = mv.id_to_name[int(seq[1])][4:].replace("_", " ")
        base = [t for i in seq[meta_len:] if int(i) < len(table) for t in table[int(i)]]
        bars = [i for i, t in enumerate(base) if t == "Bar_None"]
        if len(bars) > n_bars:
            base = base[:bars[n_bars]]
        rows.append(stats(base, None if key == "UNK" else key))
    return rows


def main():
    from generate import Sampler, build_argparser, clap_encode, load_model
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--n", type=int, default=16, help="generated pieces")
    p.add_argument("--n_ref", type=int, default=200, help="real validation pieces for the reference")
    p.add_argument("--bars", type=int, default=8)
    p.add_argument("--prompts", nargs="*", default=DEFAULT_PROMPTS)
    p.add_argument("--guidance_scale", type=float, default=3.0)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    dev = torch.device("cuda")
    state = json.loads((Path(a.ckpt) / "state.json").read_text())
    proc = Path(state["proc_dir"])
    info = json.loads((proc / "vocab_info.json").read_text())
    if info.get("profile") != "piano":
        raise SystemExit("piano_eval.py is for piano-profile checkpoints")
    table = json.loads((proc / "bpe_expansion.json").read_text())
    tok = load_tokenizer(proc / "tokenizer.json")
    mv = MetaVocab.load(proc / "meta_vocab.json")
    prompts = [a.prompts[i % len(a.prompts)] for i in range(a.n)]
    claps = clap_encode(sorted(set(prompts)))
    clap_of = dict(zip(sorted(set(prompts)), claps))
    model, cfg, _ = load_model(Path(a.ckpt), dev)
    gen_args = build_argparser().parse_args(["--ckpt", a.ckpt, "--guidance_scale", str(a.guidance_scale),
                                             "--temperature", str(a.temperature), "--top_p", str(a.top_p),
                                             "--seed", str(a.seed)])
    gen_args.proc_resolved = str(proc)
    S = Sampler(model, cfg, tok, mv, info, gen_args, dev)
    rows, failures, t0 = [], [], time.time()
    for i, prompt in enumerate(prompts):
        meta_seq, logits = S.metadata(clap_of[prompt])
        meta = S.decode_meta(meta_seq)
        try:
            new = S.generate_bars(meta_seq, [], logits, clap_of[prompt], a.bars, S.music_allowed([0]))
        except RuntimeError as e:
            failures.append({"prompt": prompt, "meta": meta, "error": str(e)})
            continue
        base = [t for j in new for t in S.expansion[j]]
        r = stats(base, meta["key"])
        r.update({"prompt": prompt, "key": meta["key"], "tempo_bpm_center": meta["tempo_bpm_center"]})
        rows.append(r)
    ref = real_reference(proc, table, mv, a.n_ref, a.bars)
    report = {"ckpt": a.ckpt, "n_generated": a.n, "generation_failures": len(failures),
              "generated": summarize(rows), "real_val_reference": summarize(ref),
              "seconds": round(time.time() - t0, 1), "failures": failures, "pieces": rows}
    out = Path(a.out) if a.out else Path(a.ckpt) / "piano_eval.json"
    out.write_text(json.dumps(report, indent=1))
    print(f"generated {len(rows)}/{a.n} ok, {len(failures)} failures")
    print(f"{'metric':15s} {'generated':>18s} {'real (val)':>18s}")
    for k in report["real_val_reference"]:
        g = report["generated"].get(k, {"mean": math.nan, "std": math.nan})
        r = report["real_val_reference"][k]
        print(f"{k:15s} {g['mean']:9.3f} ± {g['std']:<6.3f} {r['mean']:9.3f} ± {r['std']:<6.3f}")
    print(f"written {out}")


if __name__ == "__main__":
    main()
