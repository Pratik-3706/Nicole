"""Shared definitions: paths, metadata control-token vocabulary, tokenizer construction.

The model vocabulary is laid out as:
    [0, V_midi)                       -> MidiTok REMI tokens (incl. PAD_None=0, BOS_None, EOS_None)
    [V_midi, V_midi + V_meta)         -> explicit metadata control tokens (KEY_*, TEMPO_*, INST_*, META_END)

A training sequence (discrete part) is:
    BOS  KEY_x  TS_z  TEMPO_y  INST_a [INST_b ...]  META_END  <REMI tokens ...>  [EOS]
and is preceded inside the model by K continuous soft-prefix vectors produced from the CLAP embedding.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW = DATA / "raw"
PREP = DATA / "prep"          # output of data_prep.py (filtered MIDI + manifests)
PROC = DATA / "processed"     # output of preprocess.py (tokens memmap, CLAP embeddings, vocab)

KEYS = [f"{n} {m}" for m in ("major", "minor")
        for n in ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")]
# Source metadata spells some keys with sharps/flats inconsistently; normalise enharmonics.
_ENHARMONIC = {"Db": "C#", "D#": "Eb", "Gb": "F#", "G#": "Ab", "A#": "Bb", "Cb": "B", "Fb": "E", "E#": "F", "B#": "C"}

# BPM bin edges (left-closed). 14 bins.
TEMPO_EDGES = [0, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 165, 180, 200]

# Time signatures kept by data_prep and representable by the tokenizer (TimeSig tokens).
TIME_SIGNATURES = ["4/4", "3/4", "2/4", "2/2", "6/8", "3/8", "12/8", "6/4", "5/4"]
_TS_RANGE = {}
for _ts in TIME_SIGNATURES:
    _n, _d = (int(x) for x in _ts.split("/"))
    _TS_RANGE.setdefault(_d, []).append(_n)

MAX_META_INSTRUMENTS = 4
DRUM_PROGRAM = 128  # the metadata encodes drums as instrument number 128


def normalise_key(key: str | None) -> str | None:
    if not key:
        return None
    parts = key.strip().split()
    if len(parts) != 2:
        return None
    note, mode = parts
    note = _ENHARMONIC.get(note, note)
    k = f"{note} {mode}"
    return k if k in KEYS else None


def tempo_bin(bpm: float) -> int:
    b = 0
    for i, e in enumerate(TEMPO_EDGES):
        if bpm >= e:
            b = i
    return b


def tempo_bin_center(b: int) -> float:
    lo = TEMPO_EDGES[b]
    hi = TEMPO_EDGES[b + 1] if b + 1 < len(TEMPO_EDGES) else lo + 30
    return (lo + hi) / 2


class MetaVocab:
    """Discrete metadata control tokens, offset after the MidiTok vocabulary."""

    def __init__(self, offset: int, instruments: bool = True):
        """instruments=False is the piano-only profile: no INST tokens; block = KEY TS TEMPO META_END."""
        self.offset = offset
        self.instruments = instruments
        names = ["META_END", "KEY_UNK"] + [f"KEY_{k.replace(' ', '_')}" for k in KEYS]
        names += [f"TS_{t}" for t in TIME_SIGNATURES]
        names += [f"TEMPO_{i}" for i in range(len(TEMPO_EDGES))]
        if instruments:
            names += [f"INST_{p}" for p in range(129)]  # 0..127 GM programs, 128 = drums
        self.names = names
        self.name_to_id = {n: offset + i for i, n in enumerate(names)}
        self.id_to_name = {v: k for k, v in self.name_to_id.items()}

    def __len__(self):
        return len(self.names)

    @property
    def meta_end(self) -> int:
        return self.name_to_id["META_END"]

    def key_id(self, key: str | None) -> int:
        k = normalise_key(key)
        return self.name_to_id["KEY_UNK" if k is None else f"KEY_{k.replace(' ', '_')}"]

    def ts_id(self, ts: str) -> int:
        if ts not in TIME_SIGNATURES:
            raise ValueError(f"unsupported time signature {ts!r}; supported: {TIME_SIGNATURES}")
        return self.name_to_id[f"TS_{ts}"]

    def tempo_id(self, bpm: float) -> int:
        return self.name_to_id[f"TEMPO_{tempo_bin(bpm)}"]

    def inst_id(self, program: int) -> int:
        return self.name_to_id[f"INST_{int(program)}"]

    def ids_of_prefix(self, prefix: str) -> list[int]:
        return [i for n, i in self.name_to_id.items() if n.startswith(prefix)]

    def encode(self, key: str | None, ts: str, bpm: float, instruments: list[int] | None = None) -> list[int]:
        """Metadata block WITHOUT the leading BOS: KEY TS TEMPO [INST..] META_END."""
        if not self.instruments:
            return [self.key_id(key), self.ts_id(ts), self.tempo_id(bpm), self.meta_end]
        inst = [int(p) for p in (instruments or [])][:MAX_META_INSTRUMENTS]
        if not inst:
            raise ValueError("at least one instrument is required for the metadata block")
        return ([self.key_id(key), self.ts_id(ts), self.tempo_id(bpm)]
                + [self.inst_id(p) for p in inst] + [self.meta_end])

    def save(self, path: Path):
        path.write_text(json.dumps({"offset": self.offset, "names": self.names, "instruments": self.instruments,
                                    "tempo_edges": TEMPO_EDGES, "time_signatures": TIME_SIGNATURES}, indent=1))

    @classmethod
    def load(cls, path: Path) -> "MetaVocab":
        d = json.loads(path.read_text())
        mv = cls(d["offset"], d.get("instruments", True))
        if mv.names != d["names"] or d["tempo_edges"] != TEMPO_EDGES:
            raise RuntimeError(f"metadata vocab at {path} does not match code definition")
        return mv


def build_tokenizer():
    """REMI with programs and chords, as required. Deterministic config, saved alongside data."""
    from miditok import REMI, TokenizerConfig

    cfg = TokenizerConfig(
        pitch_range=(21, 109),
        beat_res={(0, 4): 8, (4, 12): 4},
        num_velocities=16,
        special_tokens=["PAD", "BOS", "EOS"],
        use_chords=True,
        use_rests=False,
        use_tempos=True,
        use_time_signatures=True,
        time_signature_range=_TS_RANGE,
        use_programs=True,
        one_token_stream_for_programs=True,
        num_tempos=32,
        tempo_range=(40, 250),
    )
    return REMI(cfg)


_CHROMA = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


def transpose_key(key: str | None, semitones: int) -> str | None:
    """'F minor', +2 -> 'G minor'. Spelling follows KEYS."""
    k = normalise_key(key)
    if k is None:
        return None
    note, mode = k.split()
    return f"{_CHROMA[(_CHROMA.index(note) + semitones) % 12]} {mode}"


def build_piano_tokenizer():
    """Piano-only REMI: no Program tokens (single instrument), chords, tempos, time signatures,
    and sustain-pedal tokens (essential for piano legato), 32 velocity levels for dynamics."""
    from miditok import REMI, TokenizerConfig

    cfg = TokenizerConfig(
        pitch_range=(21, 108),   # this MidiTok version treats the upper bound as inclusive: A0..C8
        beat_res={(0, 4): 8, (4, 12): 4},
        num_velocities=32,
        special_tokens=["PAD", "BOS", "EOS"],
        use_chords=True,
        use_rests=False,
        use_tempos=True,
        use_time_signatures=True,
        time_signature_range=_TS_RANGE,
        use_sustain_pedals=True,
        sustain_pedal_duration=False,
        use_programs=False,
        num_tempos=32,
        tempo_range=(40, 250),
    )
    return REMI(cfg)


def clap_text_features(model, inputs) -> "torch.Tensor":
    """Projected 512-d CLAP text embedding, L2-normalised. Handles both transformers APIs
    (older versions return a tensor; v5 returns an output object whose pooler_output holds it)."""
    import torch
    out = model.get_text_features(**inputs)
    feats = out if torch.is_tensor(out) else out.pooler_output
    if feats is None or feats.shape[-1] != 512:
        raise RuntimeError(f"unexpected CLAP text feature output: {type(out)}")
    return torch.nn.functional.normalize(feats.float(), dim=-1)


def load_tokenizer(path: Path):
    from miditok import REMI
    return REMI(params=path)
