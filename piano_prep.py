"""Piano-only dataset ingestion for the captioned MIDI corpus.

Every file is reduced to a single piano part: all non-drum tracks whose GM program is in the
piano family (0-7) are merged into one track (program 0), keeping their notes and sustain-pedal
events, plus the score's tempo, time-signature and key-signature events. Everything else
(drums, other instruments) is dropped.

Three categories, decided from the metadata and confirmed on the MIDI itself:
  solo     all instruments are acoustic piano (GM 0-3): music AND caption describe a piano piece.
           Used for pre-training and, if the caption/tags are confident, for text fine-tuning.
  family   all instruments are piano-family (GM 0-7, e.g. electric piano, harpsichord):
           pre-training only.
  extract  mixed arrangement whose MAIN instrument (most played) is acoustic piano: only the piano
           part is kept; its caption describes the full band, so it is pre-training only.

The archive is streamed once and never extracted to disk; only the piano parts are written.
Splits follow the corpus' official train/test flag; validation is a deterministic hash-based
slice of the official train portion only (no file can appear in two splits).

Outputs (data/prep_piano/):
  midi/{split}/{id}.mid         piano-only MIDI
  manifest_{train,val,test}.jsonl
  prep_report.json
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

from common import DATA, RAW, TIME_SIGNATURES, normalise_key
from data_prep import h01, match_member

PREP_PIANO = DATA / "prep_piano"
ACOUSTIC = {0, 1, 2, 3}
PIANO_FAMILY = set(range(8))
PIANO_PITCH = (21, 108)


def categorize(row: dict) -> str | None:
    inst = [int(x) for x in (row.get("instrument_numbers_sorted") or [])]
    if not inst:
        return None
    s = set(inst)
    if s <= ACOUSTIC:
        return "solo"
    if s <= PIANO_FAMILY:
        return "family"
    if inst[0] in ACOUSTIC:
        return "extract"
    return None


def meta_ok(row: dict, a, stats: Counter) -> str | None:
    cat = categorize(row)
    if cat is None or (cat == "extract" and not a.use_extracted) or (cat == "family" and not a.use_family):
        stats["meta_reject_not_piano"] += 1
        return None
    if row.get("time_signature") not in TIME_SIGNATURES:
        stats["meta_reject_timesig"] += 1
        return None
    tempo = row.get("tempo")
    if tempo is None or not (30 <= float(tempo) <= 260):
        stats["meta_reject_tempo"] += 1
        return None
    if normalise_key(row.get("key")) is None:
        stats["meta_reject_key"] += 1
        return None
    if (row.get("duration") or 0) < a.min_duration_s:
        stats["meta_reject_duration"] += 1
        return None
    return cat


def text_ok(row: dict, a) -> bool:
    """Caption/tag confidence gate for the text fine-tuning subset (solo pieces only)."""
    cap = (row.get("caption") or "").strip()
    gp, mp = row.get("genre_prob") or [0], row.get("mood_prob") or [0]
    return len(cap) >= 20 and gp[0] >= a.genre_prob_min and mp[0] >= a.mood_prob_min


def cc64_intervals(track) -> list[tuple[int, int]]:
    """Sustain-down intervals from a track's RAW CC64 events (value >= 64 = down, < 64 = up).
    Track.pedals is not used: for some multi-track files the derived pedals are wrong (all start at
    0), which would erase the releases between presses. A pedal still down at the end of the track
    is closed at the track's last note end."""
    iv, start = [], None
    for c in sorted((c for c in track.controls if c.number == 64), key=lambda c: c.time):
        if c.value >= 64 and start is None:
            start = int(c.time)
        elif c.value < 64 and start is not None:
            if c.time > start:
                iv.append((start, int(c.time)))
            start = None
    if start is not None:
        end = int(track.end())
        if end > start:
            iv.append((start, end))
    return iv


def union_intervals(intervals) -> list[list[int]]:
    merged: list[list[int]] = []
    for s, e in sorted(intervals):
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return merged


def extract_piano(data: bytes, a, stats: Counter):
    """Parse from memory, merge piano-family tracks into one piano track. Returns (score, info)."""
    from symusic import ControlChange, Score, Track
    try:
        score = Score.from_midi(data)
    except Exception:
        stats["midi_reject_corrupt"] += 1
        return None, None
    piano_tracks = [t for t in score.tracks if not t.is_drum and int(t.program) in PIANO_FAMILY and len(t.notes)]
    if not piano_tracks:
        stats["midi_reject_no_piano_track"] += 1
        return None, None
    out = Score(score.ticks_per_quarter)
    out.tempos = score.tempos.copy()
    out.time_signatures = score.time_signatures.copy()
    out.key_signatures = score.key_signatures.copy()
    piano = Track(name="piano", program=0, is_drum=False)
    for t in piano_tracks:
        piano.notes.extend(t.notes)
    # Sustain: read each source track's raw CC64 transitions, take the union of the down intervals
    # (merged tracks may overlap), and write each merged interval as one CC64 127 ... 0 pair.
    # symusic serialises CC64 controls (not Track.pedals), so controls are what reaches the file.
    merged = union_intervals(iv for t in piano_tracks for iv in cc64_intervals(t))
    for s, e in merged:
        piano.controls.append(ControlChange(s, 64, 127))
        piano.controls.append(ControlChange(e, 64, 0))
    piano.sort()
    out.tracks.append(piano)

    notes = piano.notes
    n = len(notes)
    if n < a.min_notes:
        stats["midi_reject_too_few_notes"] += 1
        return None, None
    tpq = out.ticks_per_quarter
    span_beats = (piano.end() - piano.start()) / max(tpq, 1)
    if span_beats < a.min_beats:
        stats["midi_reject_too_short"] += 1
        return None, None
    density = n / max(span_beats, 1e-6)
    if density > a.max_notes_per_beat:
        stats["midi_reject_cluttered"] += 1
        return None, None
    lo, hi = min(x.pitch for x in notes), max(x.pitch for x in notes)
    if lo < PIANO_PITCH[0] or hi > PIANO_PITCH[1]:
        stats["midi_reject_out_of_piano_range"] += 1
        return None, None
    # a real piano part plays across the piece, not just an intro or a few hits
    total_beats = max(t.end() for t in score.tracks if len(t.notes)) / max(tpq, 1)
    if span_beats < a.min_coverage * total_beats:
        stats["midi_reject_low_coverage"] += 1
        return None, None
    return out, {"n_notes": n, "beats": round(span_beats, 1), "pitch_lo": lo, "pitch_hi": hi,
                 "n_pedals": len(merged), "n_source_tracks": len(piano_tracks), "_pedal_iv": merged}


def pedal_roundtrip_ok(score, expected: list[list[int]]) -> bool:
    """Serialise to MIDI bytes, parse back, and require the raw CC64 intervals to equal `expected`."""
    from symusic import Score
    back = Score.from_midi(score.dumps_midi())
    return len(back.tracks) == 1 and [list(x) for x in cc64_intervals(back.tracks[0])] == [list(x) for x in expected]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--meta", default=str(RAW / "metadata.jsonl"))
    p.add_argument("--tar", default=str(RAW / "midi_archive.tar.gz"))
    p.add_argument("--out", default=str(PREP_PIANO))
    p.add_argument("--val_frac", type=float, default=0.03)
    p.add_argument("--use_extracted", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--use_family", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--genre_prob_min", type=float, default=0.20)
    p.add_argument("--mood_prob_min", type=float, default=0.08)
    p.add_argument("--min_duration_s", type=float, default=15)
    p.add_argument("--min_notes", type=int, default=100)
    p.add_argument("--min_beats", type=float, default=32)
    p.add_argument("--max_notes_per_beat", type=float, default=24)
    p.add_argument("--min_coverage", type=float, default=0.5,
                   help="piano part must span at least this fraction of the piece")
    a = p.parse_args()

    out = Path(a.out)
    (out / "midi").mkdir(parents=True, exist_ok=True)
    stats = Counter()
    t0 = time.time()
    cand = {}
    with open(a.meta, encoding="utf8") as f:
        for line in f:
            row = json.loads(line)
            stats["meta_total"] += 1
            cat = meta_ok(row, a, stats)
            if cat is None:
                continue
            split = "test" if row["test_set"] else ("val" if h01(row["location"]) < a.val_frac else "train")
            cand[row["location"]] = {
                "id": hashlib.sha1(row["location"].encode()).hexdigest()[:16],
                "location": row["location"], "split": split, "category": cat,
                "has_text": cat == "solo" and text_ok(row, a),
                "caption": (row.get("caption") or "").strip(),
                "key": normalise_key(row.get("key")), "tempo": float(row["tempo"]),
                "tempo_word": row.get("tempo_word"), "time_signature": row["time_signature"],
                "genre": row.get("genre"), "genre_prob": row.get("genre_prob"),
                "mood": row.get("mood"), "mood_prob": row.get("mood_prob"),
            }
    stats["meta_pass"] = len(cand)
    print(f"[meta] {stats['meta_total']} rows -> {len(cand)} piano candidates ({time.time()-t0:.1f}s): "
          + str(Counter((c["split"], c["category"]) for c in cand.values()).most_common()), flush=True)

    t0 = time.time()
    kept = {"train": [], "val": [], "test": []}
    with tarfile.open(a.tar, mode="r|gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            stats["tar_members"] += 1
            loc = match_member(m.name, cand)
            if loc is None:
                continue
            fobj = tf.extractfile(m)
            if fobj is None:
                stats["midi_reject_unreadable"] += 1
                continue
            score, info = extract_piano(fobj.read(), a, stats)
            if score is None:
                continue
            expected_iv = info.pop("_pedal_iv")
            if not pedal_roundtrip_ok(score, expected_iv):
                raise RuntimeError(f"sustain pedal changed in MIDI round-trip for {loc}")
            stats["with_sustain"] += bool(info["n_pedals"])
            rec = cand[loc]
            rec.update(info)
            dst = out / "midi" / rec["split"] / f"{rec['id']}.mid"
            dst.parent.mkdir(parents=True, exist_ok=True)
            score.dump_midi(str(dst))
            rec["path"] = str(dst.relative_to(out)).replace("\\", "/")
            kept[rec["split"]].append(rec)
            stats[f"kept_{rec['category']}"] += 1
            if stats["tar_members"] % 20000 == 0:
                print(f"[tar] {stats['tar_members']} members, kept {sum(map(len, kept.values()))} "
                      f"({time.time()-t0:.0f}s)", flush=True)
    print(f"[tar] done in {time.time()-t0:.0f}s", flush=True)

    seen = {}
    for k, rs in kept.items():
        rs.sort(key=lambda r: h01("order:" + r["location"]))
        for r in rs:
            if r["location"] in seen:
                raise RuntimeError(f"LEAKAGE: {r['location']} in {seen[r['location']]} and {k}")
            seen[r["location"]] = k
        with open(out / f"manifest_{k}.jsonl", "w", encoding="utf8") as f:
            for r in rs:
                f.write(json.dumps(r) + "\n")
        by = Counter(r["category"] for r in rs)
        print(f"[manifest] {k}: {len(rs)} pieces {dict(by)}, with text: {sum(r['has_text'] for r in rs)}", flush=True)
    report = dict(stats)
    report["args"] = vars(a)
    report["manifest"] = {k: {"pieces": len(rs), "with_text": sum(r["has_text"] for r in rs),
                              **Counter(r["category"] for r in rs)} for k, rs in kept.items()}
    (out / "prep_report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    sys.exit(main())
