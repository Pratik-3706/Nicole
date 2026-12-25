"""Data integrity checks for Nicole LXM 1.0 particle datasets."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from core.common import PREP, PROC, RAW
from core.particles import F_PITCH, F_TYPE, N_BAR_TARGET, N_FIELDS, N_PITCH, T_NOTE, decode_particles, encode_score

FAILS: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{': ' + detail if detail else ''}")
    if not ok:
        FAILS.append(name)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--proc", default=str(PROC))
    p.add_argument("--prep", default=str(PREP))
    p.add_argument("--meta", default=str(RAW / "metadata.jsonl"))
    p.add_argument("--midi_sample", type=int, default=50)
    a = p.parse_args()
    proc, prep = Path(a.proc), Path(a.prep)

    # Split integrity
    man = {
        s: [json.loads(l) for l in open(prep / f"manifest_{s}.jsonl", encoding="utf8")]
        for s in ("train", "val", "test")
    }
    locs = {s: {r["location"] for r in rs} for s, rs in man.items()}
    ids = {s: {r["id"] for r in rs} for s, rs in man.items()}
    overlap = sum(
        len(locs[x] & locs[y]) + len(ids[x] & ids[y])
        for x, y in [("train", "val"), ("train", "test"), ("val", "test")]
    )
    check("manifests disjoint (location and id)", overlap == 0, f"{overlap} shared")

    if Path(a.meta).exists():
        official_test = set()
        with open(a.meta, encoding="utf8") as f:
            for line in f:
                r = json.loads(line)
                if r["test_set"]:
                    official_test.add(r["location"])
        leaked = len((locs["train"] | locs["val"]) & official_test)
        misplaced = len(locs["test"] - official_test)
        check("official test pieces only in test", leaked == 0 and misplaced == 0, f"{leaked} leaked, {misplaced} misplaced")

    pieces = {
        s: [json.loads(l) for l in open(proc / f"{s}_pieces.jsonl", encoding="utf8")]
        for s in ("train", "val", "test")
    }
    pid = {s: {r["id"] for r in rs} for s, rs in pieces.items()}
    ov2 = sum(len(pid[x] & pid[y]) for x, y in [("train", "val"), ("train", "test"), ("val", "test")])
    check("processed splits disjoint by piece id", ov2 == 0, f"{ov2} shared")
    aug = {s: sum(r["transpose"] != 0 for r in rs) for s, rs in pieces.items()}
    check("val/test never augmented", aug["val"] == 0 and aug["test"] == 0, f"transposed: {aug}")

    # Text conditioning + array sanity
    for s, rs in pieces.items():
        idx = np.load(proc / f"{s}_index.npy")
        bad = sum(1 for r in rs if r["has_text"] and r["category"] != "solo")
        mism = int(sum((idx[i, 4] > 0) != rs[i]["has_text"] for i in range(len(rs))))
        check(f"{s}: text only on solo pieces", bad == 0 and mism == 0, f"{bad} non-solo, {mism} mismatches")

        ev = np.memmap(proc / f"{s}_events.bin", dtype=np.int16, mode="r").reshape(-1, N_FIELDS)
        note_p = ev[ev[:, F_TYPE] == T_NOTE, F_PITCH]
        if len(note_p):
            check(f"{s}: pitches within 88 piano keys", int(note_p.min()) >= 0 and int(note_p.max()) < N_PITCH)
        wv = np.memmap(proc / f"{s}_waves.bin", dtype=np.float16, mode="r").reshape(-1, N_BAR_TARGET)
        check(f"{s}: bar waves finite", bool(np.isfinite(wv).all()))

        t5 = np.load(proc / f"{s}_text_t5.npy", mmap_mode="r")
        clap = np.load(proc / f"{s}_text_clap.npy", mmap_mode="r")
        check(f"{s}: text embeddings finite", bool(np.isfinite(t5).all() and np.isfinite(clap).all()))

    # Codec roundtrip sample
    from symusic import Score

    sample = man["train"][:a.midi_sample]
    rt_ok = 0
    for r in sample:
        sc = Score(str(prep / r["path"]))
        enc = encode_score(sc, key=r.get("key"))
        back = decode_particles(enc["events"])
        if len(back.tracks) == 1 and back.tracks[0].program == 0 and not back.tracks[0].is_drum and len(back.tracks[0].notes) > 0:
            rt_ok += 1
    check("particle codec roundtrip valid solo piano", rt_ok == len(sample), f"{rt_ok}/{len(sample)}")

    print(f"\n{'ALL CHECKS PASSED' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
