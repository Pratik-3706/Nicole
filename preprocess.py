"""Offline feature & token extraction.

  * MIDI -> MidiTok REMI (use_programs=True, use_chords=True) ids, with an explicit metadata
    control block (KEY, TEMPO bin, up to 4 INST tokens, META_END) prepended after BOS.
    All sequences of a split are appended to one flat uint16 file (memory-mapped at train time).
  * Captions -> frozen laion/clap-htsat-unfused text embeddings (FP16 on CUDA), L2-normalised,
    saved as float16 .npy. CLAP is deleted and the CUDA cache emptied when done, so it holds
    0 VRAM during training (train.py never imports transformers).
  * Tokenizer config (tokenizer.json) and metadata vocab (meta_vocab.json) are saved next to
    the data so inference reproduces the exact vocabulary.

Outputs (data/processed/):
  tokenizer.json, meta_vocab.json, vocab_info.json
  {split}_tokens.bin    uint16 flat token stream
  {split}_index.npy     int64 [N, 3] = (offset, length, meta_len)  (meta_len counts BOS..META_END)
  {split}_clap.npy      float16 [N, 512]  (row i belongs to sequence i)
  {split}_pieces.jsonl  id / caption / metadata for sequence i
  preprocess_report.json
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from common import PREP, PROC, MetaVocab, build_tokenizer, clap_text_features, load_tokenizer

_TOK = None


def _init_worker(tok_path: str):
    global _TOK
    _TOK = load_tokenizer(Path(tok_path))


def _tokenize(path: str):
    """Returns (ids list | None, error str | None)."""
    try:
        seq = _TOK.encode(Path(path))
        if isinstance(seq, list):  # should not happen with one_token_stream_for_programs=True
            raise RuntimeError("tokenizer returned multiple streams")
        return seq.ids, None
    except Exception as e:  # corrupt/unsupported files are reported, not hidden
        return None, f"{type(e).__name__}: {e}"


def tokenize_split(split: str, tok_path: Path, mv: MetaVocab, bos: int, eos: int, a, report: dict):
    man = PREP / f"manifest_{split}.jsonl"
    recs = [json.loads(l) for l in open(man, encoding="utf8")]
    paths = [str(PREP / r["path"]) for r in recs]
    vocab_midi = mv.offset
    t0 = time.time()
    bin_path = PROC / f"{split}_tokens.bin"
    index, kept, errors = [], [], {}
    n_short = 0
    offset = 0
    with open(bin_path, "wb") as fout, ProcessPoolExecutor(a.workers, initializer=_init_worker,
                                                           initargs=(str(tok_path),)) as ex:
        for i, (r, (ids, err)) in enumerate(zip(recs, ex.map(_tokenize, paths, chunksize=32))):
            if ids is None:
                errors[r["id"]] = err
                continue
            if len(ids) < a.min_midi_tokens:
                n_short += 1
                continue
            if max(ids) >= vocab_midi or min(ids) < 0:
                raise RuntimeError(f"token id out of MidiTok range in {r['id']}")
            meta = mv.encode(r["key"], r["time_signature"], r["tempo"], r["instruments"])
            seq = [bos] + meta + list(ids) + [eos]
            arr = np.asarray(seq, dtype=np.uint16)
            if int(arr.max()) != max(seq):
                raise RuntimeError("uint16 overflow")
            fout.write(arr.tobytes())
            index.append((offset, len(seq), 1 + len(meta)))
            offset += len(seq)
            kept.append(r)
            if (i + 1) % 2000 == 0:
                print(f"  [{split}] tokenized {i+1}/{len(recs)} ({time.time()-t0:.0f}s)", flush=True)
    np.save(PROC / f"{split}_index.npy", np.asarray(index, dtype=np.int64).reshape(-1, 3))
    with open(PROC / f"{split}_pieces.jsonl", "w", encoding="utf8") as f:
        for r in kept:
            f.write(json.dumps({k: r[k] for k in ("id", "location", "caption", "key", "time_signature", "tempo",
                                                  "instruments", "genre", "mood")}) + "\n")
    lens = np.asarray([x[1] for x in index])
    report[split] = {"manifest": len(recs), "kept": len(kept), "tokenize_errors": len(errors),
                     "too_short": n_short, "total_tokens": int(offset),
                     "len_mean": float(lens.mean()) if len(lens) else 0,
                     "len_median": float(np.median(lens)) if len(lens) else 0,
                     "frac_longer_than_1024": float((lens > 1025).mean()) if len(lens) else 0,
                     "error_examples": dict(list(errors.items())[:10])}
    print(f"[{split}] kept {len(kept)}/{len(recs)} (errors {len(errors)}, short {n_short}), "
          f"{offset} tokens, {time.time()-t0:.0f}s", flush=True)
    return [r["caption"] for r in kept]


def encode_clap(captions_by_split: dict, a, report: dict):
    import torch
    from transformers import ClapModel, ClapProcessor

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for CLAP encoding (torch.cuda.is_available() is False)")
    dev = torch.device("cuda")
    t0 = time.time()
    model = ClapModel.from_pretrained(a.clap_model, torch_dtype=torch.float16).to(dev).eval()
    proc = ClapProcessor.from_pretrained(a.clap_model)
    for split, caps in captions_by_split.items():
        out = np.lib.format.open_memmap(PROC / f"{split}_clap.npy", mode="w+", dtype=np.float16,
                                        shape=(len(caps), 512))
        with torch.inference_mode():
            for s in range(0, len(caps), a.clap_batch):
                batch = caps[s:s + a.clap_batch]
                inp = proc(text=batch, return_tensors="pt", padding=True, truncation=True)
                inp = {k: v.to(dev) for k, v in inp.items()}
                e = clap_text_features(model, inp)
                if not torch.isfinite(e).all():
                    raise RuntimeError(f"non-finite CLAP embedding in {split} batch {s}")
                out[s:s + len(batch)] = e.cpu().numpy().astype(np.float16)
        out.flush()
        del out
        print(f"[clap] {split}: {len(caps)} captions encoded", flush=True)
    peak = torch.cuda.max_memory_allocated() / 2**30
    del model, proc
    torch.cuda.empty_cache()
    report["clap"] = {"model": a.clap_model, "dtype": "float16", "peak_vram_gb": round(peak, 3),
                      "seconds": round(time.time() - t0, 1),
                      "vram_after_unload_gb": round(torch.cuda.memory_allocated() / 2**30, 4)}
    print(f"[clap] done, peak {peak:.2f} GB, unloaded "
          f"(allocated now {torch.cuda.memory_allocated()/2**20:.1f} MiB)", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--min_midi_tokens", type=int, default=128)
    p.add_argument("--clap_model", default="laion/clap-htsat-unfused")
    p.add_argument("--clap_batch", type=int, default=64)
    a = p.parse_args()

    PROC.mkdir(parents=True, exist_ok=True)
    tok = build_tokenizer()
    tok_path = PROC / "tokenizer.json"
    tok.save(tok_path)
    tok = load_tokenizer(tok_path)  # round-trip to guarantee the saved config is what we use
    vocab_midi = len(tok)
    mv = MetaVocab(offset=vocab_midi)
    mv.save(PROC / "meta_vocab.json")
    pad, bos, eos = tok["PAD_None"], tok["BOS_None"], tok["EOS_None"]
    bar_id = tok["Bar_None"]
    info = {"vocab_midi": vocab_midi, "vocab_meta": len(mv), "vocab_size": vocab_midi + len(mv),
            "pad_id": pad, "bos_id": bos, "eos_id": eos, "bar_id": bar_id}
    if info["vocab_size"] >= 65535:
        raise RuntimeError("vocab too large for uint16 storage")
    (PROC / "vocab_info.json").write_text(json.dumps(info, indent=1))
    print("[vocab]", info, flush=True)

    report = {"vocab": info}
    caps = {}
    for split in a.splits:
        caps[split] = tokenize_split(split, tok_path, mv, bos, eos, a, report)
    encode_clap(caps, a, report)
    (PROC / "preprocess_report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
