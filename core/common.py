"""Shared paths, musical constants, and utility helpers."""
from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
PREP = DATA / "prep_piano"
PROC = DATA / "processed_piano_v1"
TOOLS = ROOT / "tools"

PIANO_PITCH = (21, 108)
TICKS_PER_BEAT = 24
_CHROMA = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
KEYS = [f"{n} {m}" for m in ("major", "minor") for n in _CHROMA]
KEY_TO_ID = {k: i + 1 for i, k in enumerate(KEYS)}  # 0 = UNK
_ENHARMONIC = {
    "Db": "C#", "D#": "Eb", "Gb": "F#", "G#": "Ab",
    "A#": "Bb", "Cb": "B", "Fb": "E", "E#": "F", "B#": "C",
}

TIME_SIGNATURES = ["4/4", "3/4", "2/4", "2/2", "6/8", "3/8", "12/8", "6/4", "5/4"]
TS_TO_ID = {t: i for i, t in enumerate(TIME_SIGNATURES)}
TS_TICKS = {
    t: int(int(t.split("/")[0]) * TICKS_PER_BEAT * 4 // int(t.split("/")[1]))
    for t in TIME_SIGNATURES
}


def h01(s: str) -> float:
    """Deterministic hash in [0, 1)."""
    return int(hashlib.sha1(s.encode()).hexdigest()[:12], 16) / float(1 << 48)


def match_member(name: str, candidates: dict) -> str | None:
    """Match an archive member path against metadata locations."""
    parts = name.replace("\\", "/").lstrip("./").split("/")
    for i in range(len(parts)):
        loc = "/".join(parts[i:])
        if loc in candidates:
            return loc
    return None


def normalise_key(key: str | None) -> str | None:
    if not key:
        return None
    parts = key.strip().split()
    if len(parts) != 2:
        return None
    note, mode = parts
    k = f"{_ENHARMONIC.get(note, note)} {mode}"
    return k if k in KEYS else None


def key_to_id(key: str | None) -> int:
    k = normalise_key(key)
    return 0 if k is None else KEY_TO_ID[k]


def id_to_key(kid: int) -> str | None:
    return KEYS[kid - 1] if 1 <= kid <= len(KEYS) else None


def transpose_key(key: str | None, semitones: int) -> str | None:
    k = normalise_key(key)
    if k is None:
        return None
    note, mode = k.split()
    return f"{_CHROMA[(_CHROMA.index(note) + semitones) % 12]} {mode}"


def clap_text_features(model, inputs):
    """Return L2-normalised 512-d CLAP text embeddings."""
    import torch

    out = model.get_text_features(**inputs)
    feats = out if torch.is_tensor(out) else out.pooler_output
    if feats is None or feats.shape[-1] != 512:
        raise RuntimeError(f"unexpected CLAP text feature output: {type(out)}")
    return torch.nn.functional.normalize(feats.float(), dim=-1)
