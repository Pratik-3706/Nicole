"""Preprocess MIDIs into structured particle memmaps, bar waves, and Flan-T5 + CLAP features."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from core.common import PIANO_PITCH, PREP, PROC, transpose_key
from core.conditioning import encode_texts_offline
from core.particles import N_BAR_TARGET, N_FIELDS, encode_score

OFFSETS = [o for o in range(-5, 7) if o != 0]


def _h(s: str) -> int:
    return int(hashlib.sha1(s.encode()).hexdigest()[:12], 16)


def choose_offsets(rec: dict, k: int) -> list[int]:
    lo, hi = PIANO_PITCH
    ok = [o for o in OFFSETS if rec["pitch_lo"] + o >= lo and rec["pitch_hi"] + o <= hi]
    ok.sort(key=lambda o: _h(f"{rec['id']}:{o}"))
    return [0] + ok[:k]


def tempo_desc(bpm: float) -> str:
    return "slow" if bpm < 76 else "moderate" if bpm < 108 else "upbeat" if bpm < 140 else "fast"


def describe_arc(bar_waves: np.ndarray) -> str | None:
    """Synthesize a simple dynamic/density arc phrase when the piece evolves noticeably."""
    if len(bar_waves) < 8:
        return None
    mid = len(bar_waves) // 2
    d1, d2 = float(bar_waves[:mid, 0].mean()), float(bar_waves[mid:, 0].mean())
    v1, v2 = float(bar_waves[:mid, 1].mean()), float(bar_waves[mid:, 1].mean())
    if v2 - v1 > 0.14 or d2 - d1 > 0.16:
        return "starting gentle and building into a louder, denser climax"
    if v1 - v2 > 0.14 or d1 - d2 > 0.16:
        return "opening strong and gradually softening toward the end"
    return None


def tag_texts(rec: dict, key: str, bar_waves: np.ndarray) -> list[str]:
    genres = [g for g in (rec.get("genre") or []) if g][:2]
    moods = [m for m in (rec.get("mood") or []) if m][:3]
    g = genres[0] if genres else "instrumental"
    t = tempo_desc(rec["tempo"])
    out = []
    if moods:
        out.append(f"{', '.join(moods[:2])} {g} piano piece in {key}, {t} tempo")
        out.append(f"{t} {moods[0]} piano")
        out.append(f"{g} piano music, {', '.join(moods)}, {key}, {rec['time_signature']} time")
    else:
        out.append(f"{g} piano piece in {key}, {t} tempo")
    arc = describe_arc(bar_waves)
    if arc:
        out.append(f"{t} {g} solo piano {arc}")
    return out


def _encode_job(job):
    path, offset, key = job
    from symusic import Score

    try:
        score = Score(path)
        if offset:
            score = score.shift_pitch(offset)
        enc = encode_score(score, key=key)
        return enc, None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def process_split(split: str, recs: list[dict], a, report: dict) -> list[str]:
    t0 = time.time()
    jobs, meta = [], []
    for r in recs:
        offs = choose_offsets(r, a.augment) if split == "train" else [0]
        for o in offs:
            key = transpose_key(r["key"], o)
            jobs.append((str(Path(a.prep) / r["path"]), o, key))
            meta.append((r, o, key))

    ev_f = open(a.out / f"{split}_events.bin", "wb")
    tm_f = open(a.out / f"{split}_times.bin", "wb")
    bi_f = open(a.out / f"{split}_bar_idx.bin", "wb")
    wv_f = open(a.out / f"{split}_waves.bin", "wb")

    index, text_ids, pieces, texts, text_pos = [], [], [], [], {}
    errors, short, ev_off, wave_off, n_expr = {}, 0, 0, 0, 0

    with ProcessPoolExecutor(a.workers) as ex:
        for j, ((r, o, key), (enc, err)) in enumerate(zip(meta, ex.map(_encode_job, jobs, chunksize=16))):
            if enc is None:
                errors[f"{r['id']}:{o}"] = err
                continue
            ev = enc["events"]
            if len(ev) < a.min_events:
                short += 1
                continue

            times_beats = np.stack([enc["times_s"], enc["beats"]], axis=-1).astype(np.float32)
            bar_ids = enc["bar_ids"].astype(np.int32)
            waves = np.concatenate([enc["bar_waves"], enc["bar_chroma"]], axis=-1).astype(np.float16)
            assert waves.shape[1] == N_BAR_TARGET and ev.shape[1] == N_FIELDS

            ev_f.write(ev.astype(np.int16).tobytes())
            tm_f.write(times_beats.tobytes())
            bi_f.write(bar_ids.tobytes())
            wv_f.write(waves.tobytes())

            seq_texts = []
            if r["has_text"]:
                seq_texts = ([r["caption"]] if o == 0 else []) + tag_texts(r, key or "C major", enc["bar_waves"])
            t_start = len(text_ids)
            for txt in seq_texts:
                if txt not in text_pos:
                    text_pos[txt] = len(texts)
                    texts.append(txt)
                text_ids.append(text_pos[txt])

            is_expr = int(enc["is_expressive"])
            n_expr += is_expr
            n_bars = len(waves)
            index.append((ev_off, len(ev), wave_off, n_bars, len(seq_texts), t_start, o, is_expr))
            ev_off += len(ev)
            wave_off += n_bars
            pieces.append({
                "id": r["id"],
                "category": r["category"],
                "transpose": o,
                "has_text": bool(seq_texts),
                "is_expressive": bool(is_expr),
                "key": key,
                "tempo": r["tempo"],
                "time_signature": r["time_signature"],
            })
            if (j + 1) % 5000 == 0:
                print(f"  [{split}] {j + 1}/{len(jobs)} sequences ({time.time() - t0:.0f}s)", flush=True)

    ev_f.close()
    tm_f.close()
    bi_f.close()
    wv_f.close()

    np.save(a.out / f"{split}_index.npy", np.asarray(index, dtype=np.int64).reshape(-1, 8))
    np.save(a.out / f"{split}_text_ids.npy", np.asarray(text_ids, dtype=np.int64))
    with open(a.out / f"{split}_pieces.jsonl", "w", encoding="utf8") as f:
        for p in pieces:
            f.write(json.dumps(p) + "\n")
    with open(a.out / f"{split}_texts.jsonl", "w", encoding="utf8") as f:
        for t in texts:
            f.write(json.dumps(t) + "\n")

    lens = np.asarray([x[1] for x in index]) if index else np.zeros(0)
    report[split] = {
        "pieces_in_manifest": len(recs),
        "sequences": len(index),
        "sequences_with_text": int(sum(1 for x in index if x[4] > 0)),
        "expressive_sequences": int(n_expr),
        "unique_texts": len(texts),
        "augmented_copies": int(sum(1 for x in index if x[6] != 0)),
        "errors": len(errors),
        "too_short": short,
        "total_events": int(ev_off),
        "total_bars": int(wave_off),
        "len_median": float(np.median(lens)) if len(lens) else 0.0,
        "error_examples": dict(list(errors.items())[:10]),
    }
    print(
        f"[{split}] {len(index)} seqs ({report[split]['augmented_copies']} aug, {n_expr} expr), "
        f"{report[split]['sequences_with_text']} w/text, {len(texts)} uniq texts, "
        f"{ev_off} events, {wave_off} bars, errors {len(errors)}, {time.time() - t0:.0f}s",
        flush=True,
    )
    return texts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prep", default=str(PREP))
    p.add_argument("--out", default=str(PROC))
    p.add_argument("--augment", type=int, default=3)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--min_events", type=int, default=32)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--t5_model", default="google/flan-t5-large")
    p.add_argument("--t5_len", type=int, default=64)
    p.add_argument("--clap_model", default="laion/clap-htsat-unfused")
    p.add_argument("--batch_size", type=int, default=64)
    a = p.parse_args()

    a.out = Path(a.out)
    a.out.mkdir(parents=True, exist_ok=True)
    prep = Path(a.prep)
    recs = {
        s: [json.loads(l) for l in open(prep / f"manifest_{s}.jsonl", encoding="utf8")]
        for s in ("train", "val", "test")
    }
    if a.limit:
        recs = {s: r[:a.limit] for s, r in recs.items()}

    seen = {}
    for s, rs in recs.items():
        for r in rs:
            if r["location"] in seen:
                raise RuntimeError(f"leakage: {r['location']} in {seen[r['location']]} and {s}")
            seen[r["location"]] = s
            if r["has_text"] and r["category"] != "solo":
                raise RuntimeError(f"text flag on non-solo piece {r['id']} ({r['category']})")

    report: dict = {"format": "particles_v1", "augment": a.augment, "t5_model": a.t5_model, "clap_model": a.clap_model}
    texts_by_split = {s: process_split(s, recs[s], a, report) for s in ("train", "val", "test")}

    # Encode texts offline once per split so training uses zero encoder VRAM.
    d_t5 = 1024
    for s, txts in texts_by_split.items():
        if txts:
            t5, t5_mask, clap = encode_texts_offline(
                txts, t5_model_name=a.t5_model, clap_model_name=a.clap_model,
                max_len=a.t5_len, batch_size=a.batch_size,
            )
            d_t5 = int(t5.shape[-1])
            np.save(a.out / f"{s}_text_t5.npy", t5.numpy())
            np.save(a.out / f"{s}_text_t5_mask.npy", t5_mask.numpy())
            np.save(a.out / f"{s}_text_clap.npy", clap.numpy())
            print(f"[text] {s}: encoded {len(txts)} texts (d_t5={d_t5}, L={a.t5_len})", flush=True)
        else:
            np.save(a.out / f"{s}_text_t5.npy", np.zeros((0, a.t5_len, d_t5), dtype=np.float16))
            np.save(a.out / f"{s}_text_t5_mask.npy", np.zeros((0, a.t5_len), dtype=np.uint8))
            np.save(a.out / f"{s}_text_clap.npy", np.zeros((0, 512), dtype=np.float16))

    info = {
        "profile": "particles_v1",
        "n_fields": N_FIELDS,
        "d_t5": d_t5,
        "t5_len": a.t5_len,
        "t5_model": a.t5_model,
        "clap_model": a.clap_model,
    }
    (a.out / "vocab_info.json").write_text(json.dumps(info, indent=1))
    (a.out / "preprocess_report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
