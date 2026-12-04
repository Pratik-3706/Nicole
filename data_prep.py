"""Dataset ingestion & strict filtering for the captioned MIDI corpus.

Pipeline:
  1. Stream the metadata file (JSON-lines, one row per MIDI file) and apply metadata filters
     (caption present, supported time signature, 1-4 instruments, tempo sane,
     genre/mood confidence thresholds).
  2. Stream the MIDI .tar.gz archive ONCE, sequentially. Only members that passed step 1 are
     read; each is parsed from memory with symusic and checked (parses, 1-4 instruments after
     merging non-empty tracks that share a program, enough notes / length, not over-cluttered). Survivors are written to data/prep/midi/.
     The full archive is never extracted and never held in RAM.
  3. Split strictly by the corpus' official `test_set` flag. Validation is carved out of the
     official TRAIN portion only (deterministic hash of the file path), so test files can never
     reach train/val. Optional deterministic subset (--max_train) for v1 runs.

Outputs (data/prep/):
  filtered_all.jsonl            every file that passed all filters (with its split)
  manifest_{train,val,test}.jsonl   the (possibly subset) lists consumed by preprocess.py
  prep_report.json              filter statistics
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tarfile
import time
from collections import Counter
from pathlib import Path

from common import PREP, RAW, TIME_SIGNATURES, normalise_key


def h01(s: str) -> float:
    """Deterministic hash in [0,1)."""
    return int(hashlib.sha1(s.encode()).hexdigest()[:12], 16) / float(1 << 48)


def meta_filter(row: dict, a, stats: Counter) -> bool:
    cap = (row.get("caption") or "").strip()
    if len(cap) < 20:
        stats["meta_reject_caption"] += 1
        return False
    if row.get("time_signature") not in a.time_signatures:
        stats["meta_reject_timesig"] += 1
        return False
    inst = row.get("instrument_numbers_sorted") or []
    if not (a.min_tracks <= len(inst) <= a.max_tracks):
        stats["meta_reject_n_instruments"] += 1
        return False
    tempo = row.get("tempo")
    if tempo is None or not (30 <= float(tempo) <= 260):
        stats["meta_reject_tempo"] += 1
        return False
    gp, mp = row.get("genre_prob") or [0], row.get("mood_prob") or [0]
    if gp[0] < a.genre_prob_min:
        stats["meta_reject_genre_prob"] += 1
        return False
    if mp[0] < a.mood_prob_min:
        stats["meta_reject_mood_prob"] += 1
        return False
    if a.require_key and normalise_key(row.get("key")) is None:
        stats["meta_reject_key"] += 1
        return False
    if (row.get("duration") or 0) < a.min_duration_s:
        stats["meta_reject_duration"] += 1
        return False
    return True


def midi_filter(data: bytes, a, stats: Counter):
    """Returns (ok, info). Parses from memory; never trusts the file blindly."""
    from symusic import Score
    try:
        score = Score.from_midi(data)
    except Exception:
        stats["midi_reject_corrupt"] += 1
        return False, None
    tracks = [t for t in score.tracks if len(t.notes) > 0]
    # tracks sharing a program are one instrument (the tokenizer merges them in its single stream)
    instruments = {(128 if t.is_drum else int(t.program)) for t in tracks}
    if not (a.min_tracks <= len(instruments) <= a.max_tracks):
        stats["midi_reject_n_tracks"] += 1
        return False, None
    n_notes = sum(len(t.notes) for t in tracks)
    if n_notes < a.min_notes:
        stats["midi_reject_too_few_notes"] += 1
        return False, None
    tpq = score.ticks_per_quarter
    end_tick = max(t.end() for t in tracks)
    beats = end_tick / max(tpq, 1)
    if beats < a.min_beats:
        stats["midi_reject_too_short"] += 1
        return False, None
    density = n_notes / max(beats, 1e-6)
    if density > a.max_notes_per_beat:
        stats["midi_reject_cluttered"] += 1
        return False, None
    pitches = set()
    for t in tracks:
        if not t.is_drum:
            pitches.update(n.pitch for n in t.notes)
    if not pitches and all(t.is_drum for t in tracks):
        stats["midi_reject_drums_only"] += 1
        return False, None
    return True, {"n_tracks": len(tracks), "n_instruments": len(instruments), "n_notes": n_notes, "beats": round(beats, 1),
                  "programs": sorted({(128 if t.is_drum else int(t.program)) for t in tracks})}


def match_member(name: str, cand: dict) -> str | None:
    """Map an archive member path to a metadata `location` by dropping leading path components
    (e.g. './' or an extra top-level folder) until it matches. No folder names are hardcoded."""
    parts = name.replace("\\", "/").lstrip("./").split("/")
    for i in range(len(parts)):
        loc = "/".join(parts[i:])
        if loc in cand:
            return loc
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--meta", default=str(RAW / "metadata.jsonl"))
    p.add_argument("--tar", default=str(RAW / "midi_archive.tar.gz"))
    p.add_argument("--out", default=str(PREP))
    p.add_argument("--max_train", type=int, default=0, help="deterministic train subset size; 0 = full filtered set")
    p.add_argument("--val_frac", type=float, default=0.03, help="fraction of official TRAIN files used for val")
    p.add_argument("--max_test", type=int, default=0, help="cap on test files written to manifest (0 = all)")
    p.add_argument("--min_tracks", type=int, default=1)
    p.add_argument("--max_tracks", type=int, default=4)
    p.add_argument("--genre_prob_min", type=float, default=0.20)
    p.add_argument("--mood_prob_min", type=float, default=0.08)
    p.add_argument("--require_key", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--time_signatures", nargs="+", default=TIME_SIGNATURES,
                   help="time signatures to keep (must be a subset of common.TIME_SIGNATURES)")
    p.add_argument("--min_duration_s", type=float, default=15)
    p.add_argument("--min_notes", type=int, default=100)
    p.add_argument("--min_beats", type=float, default=32)
    p.add_argument("--max_notes_per_beat", type=float, default=24)
    p.add_argument("--reuse", action="store_true", help="skip the tar pass if filtered_all.jsonl exists")
    a = p.parse_args()
    bad = set(a.time_signatures) - set(TIME_SIGNATURES)
    if bad:
        raise SystemExit(f"unsupported time signatures {bad}; tokenizer supports {TIME_SIGNATURES}")

    out = Path(a.out)
    midi_dir = out / "midi"
    midi_dir.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    all_path = out / "filtered_all.jsonl"

    if not (a.reuse and all_path.exists()):
        # ---- 1. metadata pass (streamed) ----
        t0 = time.time()
        cand = {}
        with open(a.meta, encoding="utf8") as f:
            for line in f:
                row = json.loads(line)
                stats["meta_total"] += 1
                if not meta_filter(row, a, stats):
                    continue
                is_test = bool(row["test_set"])
                split = "test" if is_test else ("val" if h01(row["location"]) < a.val_frac else "train")
                cand[row["location"]] = {
                    "id": hashlib.sha1(row["location"].encode()).hexdigest()[:16],
                    "location": row["location"], "split": split,
                    "caption": row["caption"].strip(),
                    "key": normalise_key(row.get("key")), "tempo": float(row["tempo"]),
                    "time_signature": row["time_signature"],
                    "instruments": [int(x) for x in row["instrument_numbers_sorted"]],
                    "genre": row.get("genre"), "genre_prob": row.get("genre_prob"),
                    "mood": row.get("mood"), "mood_prob": row.get("mood_prob"),
                }
        stats["meta_pass"] = len(cand)
        print(f"[meta] {stats['meta_total']} rows -> {len(cand)} candidates ({time.time()-t0:.1f}s)", flush=True)
        for split in ("train", "val", "test"):
            print(f"  candidates[{split}] = {sum(1 for c in cand.values() if c['split']==split)}")

        # ---- 2. single streaming pass over the archive ----
        t0 = time.time()
        found = 0
        with tarfile.open(a.tar, mode="r|gz") as tf, open(all_path, "w", encoding="utf8") as fout:
            for m in tf:
                if not m.isfile():
                    continue
                stats["tar_members"] += 1
                loc = match_member(m.name, cand)
                if loc is None:
                    continue
                found += 1
                fobj = tf.extractfile(m)
                if fobj is None:
                    stats["midi_reject_unreadable"] += 1
                    continue
                data = fobj.read()
                ok, info = midi_filter(data, a, stats)
                if not ok:
                    continue
                rec = cand[loc]
                rec.update(info)
                dst = midi_dir / rec["split"] / f"{rec['id']}.mid"
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(data)
                rec["path"] = str(dst.relative_to(out)).replace("\\", "/")
                fout.write(json.dumps(rec) + "\n")
                stats["midi_pass"] += 1
                if stats["tar_members"] % 20000 == 0:
                    print(f"[tar] {stats['tar_members']} members, {found} candidates seen, "
                          f"{stats['midi_pass']} kept ({time.time()-t0:.0f}s)", flush=True)
        stats["candidates_found_in_tar"] = found
        missing = len(cand) - found
        stats["candidates_missing_from_tar"] = missing
        print(f"[tar] done: {stats['tar_members']} members, kept {stats['midi_pass']} "
              f"({time.time()-t0:.0f}s); {missing} candidates not present in archive", flush=True)
        del cand

    # ---- 3. split manifests (deterministic subset by hash) ----
    recs = {"train": [], "val": [], "test": []}
    with open(all_path, encoding="utf8") as f:
        for line in f:
            r = json.loads(line)
            recs[r["split"]].append(r)
    for k in recs:
        recs[k].sort(key=lambda r: h01("subset:" + r["location"]))
    n_train_full = len(recs["train"])
    if a.max_train > 0:
        ratio = min(1.0, a.max_train / max(n_train_full, 1))
        recs["train"] = recs["train"][:a.max_train]
        recs["val"] = recs["val"][:max(200, int(round(len(recs["val"]) * ratio)))]
    if a.max_test > 0:
        recs["test"] = recs["test"][:a.max_test]

    # hard leakage check: no file may appear in two splits
    seen = {}
    for k, rs in recs.items():
        for r in rs:
            if r["location"] in seen:
                raise RuntimeError(f"LEAKAGE: {r['location']} in {seen[r['location']]} and {k}")
            seen[r["location"]] = k
    for r in recs["train"] + recs["val"]:
        if r["split"] == "test":
            raise RuntimeError("LEAKAGE: official test file in train/val manifest")

    for k, rs in recs.items():
        with open(out / f"manifest_{k}.jsonl", "w", encoding="utf8") as f:
            for r in rs:
                f.write(json.dumps(r) + "\n")
        print(f"[manifest] {k}: {len(rs)} files")

    report = dict(stats)
    report.update({"args": vars(a), "filtered_train_full": n_train_full,
                   "manifest_sizes": {k: len(v) for k, v in recs.items()}})
    prev = out / "prep_report.json"
    if a.reuse and prev.exists() and not stats:
        report["tar_pass"] = json.loads(prev.read_text()).get("tar_pass")
    else:
        report["tar_pass"] = {k: v for k, v in stats.items()}
    prev.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    sys.exit(main())
