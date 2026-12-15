"""Piano-only preprocessing: BPE tokenization, transposition augmentation, caption variants, CLAP.

  * Tokenizer: piano REMI (no Program tokens, sustain-pedal tokens, 88 keys) + BPE learned on a
    deterministic sample of TRAIN pieces only. BPE never merges across a bar line (verified and
    re-checked here), so bars stay addressable on BPE ids.
  * Augmentation (train split only): each piece is also stored transposed by up to --augment
    distinct offsets in [-5, +6] semitones (deterministic per piece, kept only if every note stays
    within A0..C8). The KEY control token is transposed with it. Val/test are never augmented.
  * Text: only `solo` pieces that passed the caption/tag confidence gate carry text. Their texts are
    the original caption (untransposed copy only, since captions name the key/chords) plus short
    descriptions built from the piece's real tags (genre, mood, key after transposition, tempo,
    time signature). `extract`/`family` pieces never get text: their captions describe other music.
  * CLAP: every unique text is embedded once with frozen laion/clap-htsat-unfused (FP16, CUDA),
    L2-normalised; CLAP is unloaded afterwards.

Outputs (data/processed_piano/):
  tokenizer.json, meta_vocab.json, vocab_info.json, bpe_expansion.json
  {split}_tokens.bin       uint16 flat stream
  {split}_index.npy        int64 [N, 6] = (offset, length, meta_len, n_texts, text_start, transpose)
  {split}_text_ids.npy     int64, CSR values: sequence i uses text_ids[text_start : text_start+n_texts]
  {split}_text_clap.npy    float16 [U, 512] embeddings of {split}_texts.jsonl
  {split}_pieces.jsonl     one row per sequence (piece id, category, transpose)
  preprocess_report.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from common import (DATA, MetaVocab, build_piano_tokenizer, clap_text_features, load_tokenizer,
                    transpose_key)

PREP_PIANO = DATA / "prep_piano"
PROC_PIANO = DATA / "processed_piano"
OFFSETS = [o for o in range(-5, 7) if o != 0]
PITCH_LO, PITCH_HI = 21, 108

_TOK = None
_PEDAL_IDS = None


def _h(s: str) -> int:
    return int(hashlib.sha1(s.encode()).hexdigest()[:12], 16)


def choose_offsets(rec: dict, k: int) -> list[int]:
    """Deterministic distinct transpositions that keep every note on the 88 keys."""
    ok = [o for o in OFFSETS if rec["pitch_lo"] + o >= PITCH_LO and rec["pitch_hi"] + o <= PITCH_HI]
    ok.sort(key=lambda o: _h(f"{rec['id']}:{o}"))
    return [0] + ok[:k]


def tempo_desc(bpm: float) -> str:
    return "slow" if bpm < 76 else "moderate" if bpm < 108 else "upbeat" if bpm < 140 else "fast"


def tag_texts(rec: dict, key: str) -> list[str]:
    """Short descriptions from the piece's own tags (no invented facts)."""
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
    return out


def _init(tok_path: str, pedal_ids: list[int]):
    global _TOK, _PEDAL_IDS
    _TOK = load_tokenizer(Path(tok_path))
    _PEDAL_IDS = set(pedal_ids)


def _encode(job):
    path, offset = job
    from symusic import Score
    try:
        score = Score(path)
        if offset:
            score = score.shift_pitch(offset)
        seqs = _TOK.encode(score)
        if len(seqs) != 1:
            return None, f"expected 1 piano stream, got {len(seqs)}", 0
        ids = seqs[0].ids
        return ids, None, sum(1 for i in ids if i in _PEDAL_IDS)
    except Exception as e:
        return None, f"{type(e).__name__}: {e}", 0


def expansion_table(tok) -> list[list[str]]:
    inv = {v: k for k, v in tok.vocab_model.items()}
    return [list(tok._vocab_learned_bytes_to_tokens[inv[i]]) for i in range(len(tok.vocab_model))]


def process_split(split, recs, tok_path, mv, info, table, a, report):
    t0 = time.time()
    pedal_ids = [i for i, v in enumerate(table) if any(t.startswith("Pedal") for t in v)]
    jobs, meta = [], []
    for r in recs:
        offs = choose_offsets(r, a.augment) if split == "train" else [0]
        for o in offs:
            jobs.append((str(Path(a.prep) / r["path"]), o))
            meta.append((r, o))
    out_bin = open(a.out / f"{split}_tokens.bin", "wb")
    index, text_ids, pieces, texts, text_pos = [], [], [], [], {}
    errors, short, offset, base_total, bpe_total = {}, 0, 0, 0, 0
    exp_len = np.asarray([len(v) for v in table], dtype=np.int64)
    sustain_pieces = sustain_kept = 0
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(str(tok_path), pedal_ids)) as ex:
        for j, ((r, o), (ids, err, n_ped)) in enumerate(zip(meta, ex.map(_encode, jobs, chunksize=16))):
            if ids is None:
                errors[f"{r['id']}:{o}"] = err
                continue
            if len(ids) < a.min_tokens:
                short += 1
                continue
            if o == 0 and r.get("n_pedals", 0) > 0:
                sustain_pieces += 1
                sustain_kept += n_ped > 0
            bpe_total += len(ids)
            base_total += int(exp_len[np.asarray(ids, dtype=np.int64)].sum())
            key = transpose_key(r["key"], o)
            seq = [info["bos_id"]] + mv.encode(key, r["time_signature"], r["tempo"]) + list(ids) + [info["eos_id"]]
            arr = np.asarray(seq, dtype=np.uint16)
            if int(arr.max()) != max(seq):
                raise RuntimeError("uint16 overflow")
            out_bin.write(arr.tobytes())
            seq_texts = []
            if r["has_text"]:
                seq_texts = ([r["caption"]] if o == 0 else []) + tag_texts(r, key)
            start = len(text_ids)
            for t in seq_texts:
                if t not in text_pos:
                    text_pos[t] = len(texts)
                    texts.append(t)
                text_ids.append(text_pos[t])
            index.append((offset, len(seq), 1 + 4, len(seq_texts), start, o))
            offset += len(seq)
            pieces.append({"id": r["id"], "category": r["category"], "transpose": o, "has_text": bool(seq_texts),
                           "key": key, "tempo": r["tempo"], "time_signature": r["time_signature"]})
            if (j + 1) % 5000 == 0:
                print(f"  [{split}] {j+1}/{len(jobs)} sequences ({time.time()-t0:.0f}s)", flush=True)
    out_bin.close()
    np.save(a.out / f"{split}_index.npy", np.asarray(index, dtype=np.int64).reshape(-1, 6))
    np.save(a.out / f"{split}_text_ids.npy", np.asarray(text_ids, dtype=np.int64))
    with open(a.out / f"{split}_pieces.jsonl", "w", encoding="utf8") as f:
        for p in pieces:
            f.write(json.dumps(p) + "\n")
    with open(a.out / f"{split}_texts.jsonl", "w", encoding="utf8") as f:
        for t in texts:
            f.write(json.dumps(t) + "\n")
    lens = np.asarray([x[1] for x in index])
    cats = {}
    for p in pieces:
        cats[p["category"]] = cats.get(p["category"], 0) + 1
    report[split] = {
        "pieces_in_manifest": len(recs), "sequences": len(index), "by_category": cats,
        "sequences_with_text": int(sum(1 for x in index if x[3] > 0)), "unique_texts": len(texts),
        "augmented_copies": int(sum(1 for x in index if x[5] != 0)), "errors": len(errors), "too_short": short,
        "total_tokens": int(offset), "bpe_compression": round(base_total / max(bpe_total, 1), 3),
        "len_median": float(np.median(lens)) if len(lens) else 0,
        "frac_longer_than_window": float((lens > a.window + 1).mean()) if len(lens) else 0,
        "sustain_check": {"pieces_with_pedal_in_midi": sustain_pieces, "of_which_have_pedal_tokens": sustain_kept},
        "error_examples": dict(list(errors.items())[:10])}
    print(f"[{split}] {len(index)} sequences ({report[split]['augmented_copies']} augmented), "
          f"{report[split]['sequences_with_text']} with text, {len(texts)} unique texts, {offset} tokens, "
          f"sustain kept {sustain_kept}/{sustain_pieces}, errors {len(errors)}, {time.time()-t0:.0f}s", flush=True)
    if sustain_pieces and sustain_kept < sustain_pieces:
        raise RuntimeError(f"{split}: {sustain_pieces - sustain_kept} pedalled pieces lost all Pedal tokens")
    return texts


def encode_texts(all_texts: dict, a, report):
    import torch
    from transformers import ClapModel, ClapProcessor
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for CLAP encoding")
    dev = torch.device("cuda")
    model = ClapModel.from_pretrained(a.clap_model, torch_dtype=torch.float16).to(dev).eval()
    proc = ClapProcessor.from_pretrained(a.clap_model)
    for split, texts in all_texts.items():
        out = np.lib.format.open_memmap(a.out / f"{split}_text_clap.npy", mode="w+", dtype=np.float16,
                                        shape=(len(texts), 512))
        with torch.inference_mode():
            for s in range(0, len(texts), a.clap_batch):
                b = texts[s:s + a.clap_batch]
                inp = {k: v.to(dev) for k, v in proc(text=b, return_tensors="pt", padding=True, truncation=True).items()}
                e = clap_text_features(model, inp)
                if not torch.isfinite(e).all():
                    raise RuntimeError(f"non-finite CLAP embedding ({split}, batch {s})")
                out[s:s + len(b)] = e.cpu().numpy().astype(np.float16)
        out.flush()
        del out
    peak = torch.cuda.max_memory_allocated() / 2**30
    del model, proc
    torch.cuda.empty_cache()
    report["clap"] = {"model": a.clap_model, "peak_vram_gb": round(peak, 3),
                      "allocated_after_unload_mb": round(torch.cuda.memory_allocated() / 2**20, 1)}
    print(f"[clap] {sum(map(len, all_texts.values()))} texts encoded, peak {peak:.2f} GB, unloaded", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prep", default=str(PREP_PIANO))
    p.add_argument("--out", default=str(PROC_PIANO))
    p.add_argument("--bpe_vocab", type=int, default=4096)
    p.add_argument("--bpe_files", type=int, default=6000, help="train pieces used to learn BPE")
    p.add_argument("--augment", type=int, default=3, help="extra transposed copies per train piece")
    p.add_argument("--limit", type=int, default=0, help="first N pieces per split (smoke tests); 0 = all")
    p.add_argument("--min_tokens", type=int, default=64)
    p.add_argument("--window", type=int, default=1024, help="only used for the length report")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--clap_model", default="laion/clap-htsat-unfused")
    p.add_argument("--clap_batch", type=int, default=64)
    a = p.parse_args()
    a.out = Path(a.out)
    a.out.mkdir(parents=True, exist_ok=True)
    prep = Path(a.prep)
    recs = {s: [json.loads(l) for l in open(prep / f"manifest_{s}.jsonl", encoding="utf8")] for s in ("train", "val", "test")}
    if a.limit:
        recs = {s: r[:a.limit] for s, r in recs.items()}

    # split integrity: no piece in two splits; text flag only on solo pieces
    seen = {}
    for s, rs in recs.items():
        for r in rs:
            if r["location"] in seen:
                raise RuntimeError(f"LEAKAGE: {r['location']} in {seen[r['location']]} and {s}")
            seen[r["location"]] = s
            if r["has_text"] and r["category"] != "solo":
                raise RuntimeError(f"text flag on non-solo piece {r['id']} ({r['category']})")

    t0 = time.time()
    tok = build_piano_tokenizer()
    base_vocab = len(tok)
    bpe_paths = sorted((prep / r["path"] for r in recs["train"]), key=lambda x: _h(str(x.name)))[:a.bpe_files]
    tok.train(vocab_size=a.bpe_vocab, model="BPE", files_paths=bpe_paths)
    tok_path = a.out / "tokenizer.json"
    tok.save(tok_path)
    tok = load_tokenizer(tok_path)
    table = expansion_table(tok)
    if any(v and "Bar_None" in v[1:] for v in table):
        raise RuntimeError("BPE merged across a bar line; bar-aligned windows/phases would break")
    print(f"[bpe] {base_vocab} -> {len(tok)} tokens from {len(bpe_paths)} train pieces ({time.time()-t0:.0f}s)", flush=True)
    (a.out / "bpe_expansion.json").write_text(json.dumps(table))

    mv = MetaVocab(offset=len(tok), instruments=False)
    mv.save(a.out / "meta_vocab.json")
    info = {"profile": "piano", "bpe": True, "vocab_midi": len(tok), "vocab_meta": len(mv),
            "vocab_size": len(tok) + len(mv), "pad_id": tok["PAD_None"], "bos_id": tok["BOS_None"],
            "eos_id": tok["EOS_None"], "bar_id": tok["Bar_None"],
            "bar_start_ids": [i for i, v in enumerate(table) if v and v[0] == "Bar_None"],
            "empty_ids": [i for i, v in enumerate(table) if not v]}
    (a.out / "vocab_info.json").write_text(json.dumps(info, indent=1))
    report = {"vocab": {k: v for k, v in info.items() if k not in ("bar_start_ids", "empty_ids")},
              "bpe_files": len(bpe_paths), "augment": a.augment}

    texts = {}
    for split in ("train", "val", "test"):
        texts[split] = process_split(split, recs[split], tok_path, mv, info, table, a, report)
    encode_texts(texts, a, report)
    (a.out / "preprocess_report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
