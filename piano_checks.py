"""Integrity audit for the piano-only data (re-runnable; exits non-zero on any failure).

  1. split integrity     no piece (location/id) appears in two manifests or two processed splits;
                         every official-test piece is in `test`, val/test never augmented
  2. text conditioning   only `solo` pieces carry text; extracted/piano-family pieces never do
  3. sustain             every pedalled piece kept Pedal tokens (from preprocess_report) and a
                         sample of written MIDI files still parses to sustain intervals
  4. vocabulary          88 piano keys (Pitch_21..Pitch_108), no Program tokens, BPE never merges
                         across a bar line, metadata block has no instrument slot
  5. BPE source          BPE was learned from train pieces only (recorded count <= train pieces)

Usage: python piano_checks.py [--proc data/processed_piano] [--prep data/prep_piano]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from common import DATA, MetaVocab, load_tokenizer

FAILS: list[str] = []


def check(name: str, ok: bool, detail: str = ""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{': ' + detail if detail else ''}")
    if not ok:
        FAILS.append(name)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--proc", default=str(DATA / "processed_piano"))
    p.add_argument("--prep", default=str(DATA / "prep_piano"))
    p.add_argument("--meta", default=str(DATA / "raw" / "metadata.jsonl"))
    p.add_argument("--midi_sample", type=int, default=200)
    a = p.parse_args()
    proc, prep = Path(a.proc), Path(a.prep)

    # 1. split integrity --------------------------------------------------------------
    man = {s: [json.loads(l) for l in open(prep / f"manifest_{s}.jsonl", encoding="utf8")] for s in ("train", "val", "test")}
    locs = {s: {r["location"] for r in rs} for s, rs in man.items()}
    ids = {s: {r["id"] for r in rs} for s, rs in man.items()}
    overlap = sum(len(locs[x] & locs[y]) + len(ids[x] & ids[y]) for x, y in [("train", "val"), ("train", "test"), ("val", "test")])
    check("manifests disjoint (location and id)", overlap == 0, f"{overlap} shared")
    official_test = set()
    with open(a.meta, encoding="utf8") as f:
        for line in f:
            r = json.loads(line)
            if r["test_set"]:
                official_test.add(r["location"])
    leaked = len((locs["train"] | locs["val"]) & official_test)
    misplaced = len(locs["test"] - official_test)
    check("official test pieces only in test", leaked == 0 and misplaced == 0, f"{leaked} leaked, {misplaced} non-test in test")
    pieces = {s: [json.loads(l) for l in open(proc / f"{s}_pieces.jsonl", encoding="utf8")] for s in ("train", "val", "test")}
    pid = {s: {r["id"] for r in rs} for s, rs in pieces.items()}
    ov2 = sum(len(pid[x] & pid[y]) for x, y in [("train", "val"), ("train", "test"), ("val", "test")])
    check("processed splits disjoint by piece id", ov2 == 0, f"{ov2} shared")
    check("processed pieces come from their own manifest", all(pid[s] <= ids[s] for s in pid))
    aug = {s: sum(r["transpose"] != 0 for r in rs) for s, rs in pieces.items()}
    check("val/test never augmented", aug["val"] == 0 and aug["test"] == 0, f"transposed copies: {aug}")

    # 2. text conditioning ------------------------------------------------------------
    for s, rs in pieces.items():
        idx = np.load(proc / f"{s}_index.npy")
        bad = sum(1 for r in rs if r["has_text"] and r["category"] != "solo")
        mism = int(sum((idx[i, 3] > 0) != rs[i]["has_text"] for i in range(len(rs))))
        check(f"{s}: text only on solo pieces", bad == 0 and mism == 0,
              f"{sum(r['has_text'] for r in rs)} sequences with text, {bad} non-solo with text, {mism} index mismatches")

    # 3. sustain ----------------------------------------------------------------------
    rep = json.loads((proc / "preprocess_report.json").read_text())
    for s in ("train", "val", "test"):
        sc = rep[s]["sustain_check"]
        check(f"{s}: pedalled pieces keep Pedal tokens", sc["of_which_have_pedal_tokens"] == sc["pieces_with_pedal_in_midi"],
              f"{sc['of_which_have_pedal_tokens']}/{sc['pieces_with_pedal_in_midi']}")
    from symusic import Score
    from piano_prep import cc64_intervals
    sample = [r for r in man["train"] if r.get("n_pedals", 0) > 0][:a.midi_sample]
    ok = sum(1 for r in sample if len(cc64_intervals(Score(str(prep / r["path"])).tracks[0])) == r["n_pedals"])
    check("written MIDI keeps every sustain interval", ok == len(sample), f"{ok}/{len(sample)} sampled files")
    one_track = sum(1 for r in man["train"][:a.midi_sample]
                    if (lambda sc: len(sc.tracks) == 1 and sc.tracks[0].program == 0 and not sc.tracks[0].is_drum)(Score(str(prep / r["path"]))))
    check("written MIDI is one program-0 piano track", one_track == min(a.midi_sample, len(man["train"])),
          f"{one_track}/{min(a.midi_sample, len(man['train']))}")

    # 4. vocabulary -------------------------------------------------------------------
    tok = load_tokenizer(proc / "tokenizer.json")
    base = [t for t in tok.vocab]
    pitches = sorted(int(t.split("_")[1]) for t in base if t.startswith("Pitch_"))
    check("88 piano keys", pitches[0] == 21 and pitches[-1] == 108 and len(pitches) == 88, f"Pitch_{pitches[0]}..Pitch_{pitches[-1]}")
    check("no Program tokens", not any(t.startswith("Program_") for t in base))
    table = json.loads((proc / "bpe_expansion.json").read_text())
    check("BPE never merges across a bar", not any(v and "Bar_None" in v[1:] for v in table))
    mv = MetaVocab.load(proc / "meta_vocab.json")
    check("metadata block has no instrument slot", not mv.instruments and not any(n.startswith("INST_") for n in mv.names))

    # 5. BPE source -------------------------------------------------------------------
    check("BPE learned from train pieces only", rep["bpe_files"] <= len(man["train"]),
          f"{rep['bpe_files']} files (train manifest: {len(man['train'])})")

    print(f"\n{'ALL CHECKS PASSED' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
