"""Extract single-track piano MIDIs with continuous pedals and split manifests."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tarfile
import time
from collections import Counter
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from core.common import PIANO_PITCH, PREP, RAW, TIME_SIGNATURES, h01, match_member, normalise_key

ACOUSTIC = {0, 1, 2, 3}
PIANO_FAMILY = set(range(8))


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
    cap = (row.get("caption") or "").strip()
    gp, mp = row.get("genre_prob") or [0], row.get("mood_prob") or [0]
    return len(cap) >= 20 and gp[0] >= a.genre_prob_min and mp[0] >= a.mood_prob_min


def cc64_intervals(track) -> list[tuple[int, int]]:
    """Extract sustain-down intervals from raw CC64 controls."""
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


def _merge_cc_max(tracks, cc_num: int, min_gap_ticks: int) -> list[tuple[int, int]]:
    """Merge continuous CC controls across piano tracks using max active value."""
    events = []
    for ti, t in enumerate(tracks):
        for c in t.controls:
            if c.number == cc_num:
                events.append((int(c.time), ti, int(c.value)))
    if not events:
        return []
    events.sort(key=lambda x: x[0])
    active: dict[int, int] = {}
    out: list[tuple[int, int]] = []
    for tk, ti, val in events:
        active[ti] = val
        mval = max(active.values())
        if out and tk - out[-1][0] < min_gap_ticks:
            out[-1] = (out[-1][0], mval)
        elif not out or mval != out[-1][1]:
            out.append((tk, mval))
    return out


def extract_piano(data: bytes, a, stats: Counter):
    """Merge piano-family tracks into a single program-0 track keeping continuous pedals."""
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

    tpq = max(int(out.ticks_per_quarter), 1)
    debounce_ticks = max(1, int(round(tpq * 0.04)))  # ~20ms at 120 BPM
    cc64 = _merge_cc_max(piano_tracks, 64, debounce_ticks)
    cc67 = _merge_cc_max(piano_tracks, 67, debounce_ticks)
    cc66 = _merge_cc_max(piano_tracks, 66, debounce_ticks)
    for tk, val in cc64:
        piano.controls.append(ControlChange(tk, 64, val))
    for tk, val in cc67:
        piano.controls.append(ControlChange(tk, 67, 127 if val >= 64 else 0))
    for tk, val in cc66:
        piano.controls.append(ControlChange(tk, 66, 127 if val >= 64 else 0))
    piano.sort()
    out.tracks.append(piano)

    notes = piano.notes
    n = len(notes)
    if n < a.min_notes:
        stats["midi_reject_too_few_notes"] += 1
        return None, None

    span_beats = (piano.end() - piano.start()) / tpq
    if span_beats < a.min_beats:
        stats["midi_reject_too_short"] += 1
        return None, None

    if n / max(span_beats, 1e-6) > a.max_notes_per_beat:
        stats["midi_reject_cluttered"] += 1
        return None, None

    lo, hi = min(x.pitch for x in notes), max(x.pitch for x in notes)
    if lo < PIANO_PITCH[0] or hi > PIANO_PITCH[1]:
        stats["midi_reject_out_of_piano_range"] += 1
        return None, None

    total_beats = max(t.end() for t in score.tracks if len(t.notes)) / tpq
    if span_beats < a.min_coverage * total_beats:
        stats["midi_reject_low_coverage"] += 1
        return None, None

    info = {
        "n_notes": n,
        "beats": round(span_beats, 1),
        "pitch_lo": lo,
        "pitch_hi": hi,
        "n_pedals": len(cc64_intervals(piano)),
        "n_cc67": len(cc67),
        "n_source_tracks": len(piano_tracks),
    }
    return out, info


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--meta", default=str(RAW / "metadata.jsonl"))
    p.add_argument("--tar", default=str(RAW / "midi_archive.tar.gz"))
    p.add_argument("--out", default=str(PREP))
    p.add_argument("--val_frac", type=float, default=0.03)
    p.add_argument("--use_extracted", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--use_family", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--genre_prob_min", type=float, default=0.20)
    p.add_argument("--mood_prob_min", type=float, default=0.08)
    p.add_argument("--min_duration_s", type=float, default=15)
    p.add_argument("--min_notes", type=int, default=100)
    p.add_argument("--min_beats", type=float, default=32)
    p.add_argument("--max_notes_per_beat", type=float, default=24)
    p.add_argument("--min_coverage", type=float, default=0.5)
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
                "location": row["location"],
                "split": split,
                "category": cat,
                "has_text": cat == "solo" and text_ok(row, a),
                "caption": (row.get("caption") or "").strip(),
                "key": normalise_key(row.get("key")),
                "tempo": float(row["tempo"]),
                "tempo_word": row.get("tempo_word"),
                "time_signature": row["time_signature"],
                "genre": row.get("genre"),
                "genre_prob": row.get("genre_prob"),
                "mood": row.get("mood"),
                "mood_prob": row.get("mood_prob"),
            }
    stats["meta_pass"] = len(cand)
    print(f"[meta] {stats['meta_total']} rows -> {len(cand)} candidates ({time.time() - t0:.1f}s)", flush=True)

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
                print(
                    f"[tar] {stats['tar_members']} members, kept {sum(map(len, kept.values()))} "
                    f"({time.time() - t0:.0f}s)",
                    flush=True,
                )
    print(f"[tar] done in {time.time() - t0:.0f}s", flush=True)

    seen = {}
    for split, rows in kept.items():
        rows.sort(key=lambda r: h01("order:" + r["location"]))
        for r in rows:
            if r["location"] in seen:
                raise RuntimeError(f"leakage: {r['location']} in {seen[r['location']]} and {split}")
            seen[r["location"]] = split
        with open(out / f"manifest_{split}.jsonl", "w", encoding="utf8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        by_cat = Counter(r["category"] for r in rows)
        print(f"[manifest] {split}: {len(rows)} pieces {dict(by_cat)}, with text: {sum(r['has_text'] for r in rows)}", flush=True)

    report = dict(stats)
    report["args"] = vars(a)
    report["manifest"] = {
        k: {"pieces": len(rs), "with_text": sum(r["has_text"] for r in rs), **Counter(r["category"] for r in rs)}
        for k, rs in kept.items()
    }
    (out / "prep_report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    sys.exit(main())
