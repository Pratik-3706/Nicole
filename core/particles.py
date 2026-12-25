"""Dual-clock piano event particle codec, voice tagging, and bar wave extraction."""
from __future__ import annotations

import math

import numpy as np

from core.common import PIANO_PITCH, TICKS_PER_BEAT, TIME_SIGNATURES, TS_TICKS, TS_TO_ID, key_to_id

# Event field layout (int16 [N, 11])
F_TYPE = 0
F_POS = 1
F_MICRO = 2
F_BPM = 3
F_TS = 4
F_VOICE = 5
F_PITCH = 6
F_VEL = 7
F_DUR = 8
F_CC64 = 9
F_CC67 = 10
N_FIELDS = 11

# Event types
T_PAD = 0
T_BOS = 1
T_BAR = 2
T_NOTE = 3
T_PEDAL = 4
T_EOS = 5

# Vocabulary sizes
N_TYPE = 6
N_POS = 144      # max ticks per bar (6/4 or 12/8 at 24 ticks/quarter)
N_MICRO = 31     # center 15 = 0ms, step 3ms (+/-45ms)
N_BPM = 64       # log-spaced 30..240 BPM
N_TS = len(TIME_SIGNATURES)
N_VOICE = 4      # 0=LH_bass, 1=LH_inner, 2=RH_inner, 3=RH_melody
N_PITCH = 88     # MIDI 21..108
N_VEL = 32
N_DUR = 32       # log-spaced 0.03s..8.0s
N_CC64 = 5       # off, 1/4, 1/2, 3/4, full
N_CC67 = 2       # off, on
N_KEYS = 25      # 0=UNK, 1..24=major/minor keys

N_WAVE_AXES = 10
N_BAR_TARGET = N_WAVE_AXES + 12  # 10-d emotion/texture wave + 12-d chroma

WAVE_NAMES = [
    "note_density", "vel_mean", "vel_spread", "pitch_centroid", "pitch_spread",
    "pedal_wetness", "roughness_proxy", "tonal_tension", "legato_ratio", "tempo_norm",
]

_LOG_BPM_MIN = math.log(30.0)
_LOG_BPM_MAX = math.log(240.0)
_LOG_DUR_MIN = math.log(0.03)
_LOG_DUR_MAX = math.log(8.0)

BPM_CENTERS = np.exp(np.linspace(_LOG_BPM_MIN, _LOG_BPM_MAX, N_BPM)).astype(np.float32)
DUR_CENTERS = np.exp(np.linspace(_LOG_DUR_MIN, _LOG_DUR_MAX, N_DUR)).astype(np.float32)
MICRO_CENTERS = ((np.arange(N_MICRO) - 15) * 0.003).astype(np.float32)
_CC64_VALS = np.array([0, 32, 64, 96, 127], dtype=np.int16)


def bpm_to_bin(bpm: float) -> int:
    b = max(30.0, min(240.0, float(bpm)))
    idx = (math.log(b) - _LOG_BPM_MIN) / (_LOG_BPM_MAX - _LOG_BPM_MIN) * (N_BPM - 1)
    return int(round(max(0.0, min(N_BPM - 1.0, idx))))


def bin_to_bpm(b: int) -> float:
    return float(BPM_CENTERS[max(0, min(N_BPM - 1, int(b)))])


def dur_to_bin(dur_s: float) -> int:
    d = max(0.03, min(8.0, float(dur_s)))
    idx = (math.log(d) - _LOG_DUR_MIN) / (_LOG_DUR_MAX - _LOG_DUR_MIN) * (N_DUR - 1)
    return int(round(max(0.0, min(N_DUR - 1.0, idx))))


def bin_to_dur(b: int) -> float:
    return float(DUR_CENTERS[max(0, min(N_DUR - 1, int(b)))])


def micro_to_bin(dt_s: float) -> int:
    return int(round(max(-15.0, min(15.0, dt_s / 0.003)))) + 15


def bin_to_micro(b: int) -> float:
    return (max(0, min(N_MICRO - 1, int(b))) - 15) * 0.003


def vel_to_bin(v: int) -> int:
    return int(max(0, min(N_VEL - 1, (int(v) * N_VEL) // 128)))


def bin_to_vel(b: int) -> int:
    return int(max(1, min(127, round((int(b) + 0.5) * 128.0 / N_VEL))))


def cc64_to_level(val: int) -> int:
    if val < 16:
        return 0
    if val < 48:
        return 1
    if val < 80:
        return 2
    if val < 112:
        return 3
    return 4


def level_to_cc64(lvl: int) -> int:
    return int(_CC64_VALS[max(0, min(N_CC64 - 1, int(lvl)))])


def debounce_cc(events_sec: list[tuple[float, int]], min_gap_s: float = 0.020) -> list[tuple[float, int]]:
    """Collapse rapid pedal transitions inside min_gap_s, keeping the latest value."""
    if not events_sec:
        return []
    out: list[tuple[float, int]] = []
    for t, lvl in sorted(events_sec, key=lambda x: x[0]):
        if out and t - out[-1][0] < min_gap_s:
            out[-1] = (out[-1][0], lvl)
        elif not out or lvl != out[-1][1]:
            out.append((t, lvl))
    return out


def _pedal_at(cc_events: list[tuple[float, int]], t: float, default: int = 0) -> int:
    lvl = default
    for ct, cv in cc_events:
        if ct <= t + 1e-6:
            lvl = cv
        else:
            break
    return lvl


def detect_expressive(micro_offsets_s: np.ndarray) -> bool:
    if len(micro_offsets_s) < 8:
        return False
    std = float(np.std(micro_offsets_s))
    frac_off = float(np.mean(np.abs(micro_offsets_s) > 0.004))
    return std > 0.006 and frac_off > 0.25


def assign_voices(pitches: np.ndarray, times_s: np.ndarray, cluster_gap_s: float = 0.035) -> np.ndarray:
    """Split notes into LH/RH via a fast chord-cluster DP and tag bass/melody."""
    n = len(pitches)
    voices = np.zeros(n, dtype=np.int16)
    if n == 0:
        return voices

    # Group near-simultaneous onsets into clusters.
    clusters: list[tuple[int, int]] = []
    start = 0
    for i in range(1, n):
        if times_s[i] - times_s[start] > cluster_gap_s:
            clusters.append((start, i))
            start = i
    clusters.append((start, n))

    # Candidate split index k means notes[:k] -> LH, notes[k:] -> RH (sorted by pitch).
    n_c = len(clusters)
    split_cost: list[np.ndarray] = []
    centroids: list[list[tuple[float, float]]] = []
    for s, e in clusters:
        p = np.sort(pitches[s:e])
        m = len(p)
        costs = np.zeros(m + 1, dtype=np.float32)
        cs: list[tuple[float, float]] = []
        for k in range(m + 1):
            lh = p[:k]
            rh = p[k:]
            cost = 0.0
            if len(lh) > 0:
                span = float(lh[-1] - lh[0])
                cost += max(0.0, span - 12.0) * 2.5
                lc = float(lh.mean())
                cost += max(0.0, lc - 64.0) * 0.4
            else:
                lc = 48.0
            if len(rh) > 0:
                span = float(rh[-1] - rh[0])
                cost += max(0.0, span - 12.0) * 2.5
                rc = float(rh.mean())
                cost += max(0.0, 56.0 - rc) * 0.4
            else:
                rc = 68.0
            costs[k] = cost
            cs.append((lc, rc))
        split_cost.append(costs)
        centroids.append(cs)

    # Viterbi DP across clusters to keep hands smooth over time.
    dp = [split_cost[0].copy()]
    back: list[np.ndarray] = []
    for ci in range(1, n_c):
        prev_dp = dp[-1]
        cur_c = split_cost[ci]
        m_prev = len(prev_dp)
        m_cur = len(cur_c)
        new_dp = np.full(m_cur, 1e9, dtype=np.float32)
        bp = np.zeros(m_cur, dtype=np.int32)
        for k in range(m_cur):
            lc, rc = centroids[ci][k]
            best_v, best_pk = 1e9, 0
            for pk in range(m_prev):
                plc, prc = centroids[ci - 1][pk]
                jump = 0.05 * (abs(lc - plc) + abs(rc - prc))
                v = float(prev_dp[pk]) + jump + float(cur_c[k])
                if v < best_v:
                    best_v = v
                    best_pk = pk
            new_dp[k] = best_v
            bp[k] = best_pk
        dp.append(new_dp)
        back.append(bp)

    ks = [0] * n_c
    ks[-1] = int(np.argmin(dp[-1]))
    for ci in range(n_c - 2, -1, -1):
        ks[ci] = int(back[ci][ks[ci + 1]])

    for ci, (s, e) in enumerate(clusters):
        order = np.argsort(pitches[s:e])
        k = ks[ci]
        lh_idx = order[:k]
        rh_idx = order[k:]
        for pos, rel in enumerate(lh_idx):
            voices[s + rel] = 0 if pos == 0 else 1  # LH_bass / LH_inner
        for pos, rel in enumerate(rh_idx):
            voices[s + rel] = 3 if pos == len(rh_idx) - 1 else 2  # RH_melody / RH_inner
    return voices


def _compute_roughness_proxy(pitches: np.ndarray) -> float:
    if len(pitches) < 2:
        return 0.0
    p = pitches[:64].astype(np.float32)
    diff = np.abs(p[:, None] - p[None, :])
    np.fill_diagonal(diff, 99.0)
    # Peak roughness around 1-2 semitones, scaled slightly higher in bass register.
    r = np.exp(-0.5 * ((diff - 1.2) / 0.9) ** 2) + 0.4 * np.exp(-0.5 * ((diff - 6.0) / 1.0) ** 2)
    mean_p = 0.5 * (p[:, None] + p[None, :])
    low_wt = np.clip(1.4 - mean_p / 88.0, 0.5, 1.4)
    return float(np.clip((r * low_wt).sum() / max(len(p), 1), 0.0, 2.0) / 2.0)


def _compute_bar_wave(
    pitches: np.ndarray,
    vels: np.ndarray,
    durs: np.ndarray,
    times: np.ndarray,
    bar_dur_s: float,
    cc64_vals: np.ndarray,
    bpm: float,
    key_id_val: int,
) -> tuple[np.ndarray, np.ndarray]:
    wave = np.zeros(N_WAVE_AXES, dtype=np.float32)
    chroma = np.zeros(12, dtype=np.float32)
    wave[9] = float(np.clip((math.log(max(bpm, 30.0)) - _LOG_BPM_MIN) / (_LOG_BPM_MAX - _LOG_BPM_MIN), 0.0, 1.0))
    if len(pitches) == 0:
        return wave, chroma

    pcs = pitches % 12
    for pc in pcs:
        chroma[int(pc)] += 1.0
    chroma /= max(chroma.sum(), 1.0)

    n = len(pitches)
    wave[0] = float(np.clip(n / max(bar_dur_s, 0.25) / 12.0, 0.0, 1.0))  # note_density
    wave[1] = float(np.clip(np.mean(vels) / 31.0, 0.0, 1.0))            # vel_mean
    wave[2] = float(np.clip(np.std(vels) / 10.0, 0.0, 1.0))             # vel_spread
    wave[3] = float(np.clip(np.mean(pitches) / 87.0, 0.0, 1.0))         # pitch_centroid
    wave[4] = float(np.clip((np.max(pitches) - np.min(pitches)) / 60.0, 0.0, 1.0))  # pitch_spread
    wave[5] = float(np.clip(np.mean(cc64_vals) / 4.0, 0.0, 1.0))        # pedal_wetness
    wave[6] = _compute_roughness_proxy(pitches)                         # roughness_proxy

    # Tonal tension = fraction of notes outside the piece key scale.
    if 1 <= key_id_val <= 24:
        root = (key_id_val - 1) % 12
        is_minor = (key_id_val - 1) >= 12
        scale = {(root + s) % 12 for s in ([0, 2, 3, 5, 7, 8, 10, 11] if is_minor else [0, 2, 4, 5, 7, 9, 11])}
        out_key = sum(1 for pc in pcs if int(pc) not in scale) / n
    else:
        out_key = 0.0
    wave[7] = float(np.clip(out_key, 0.0, 1.0))

    # Legato ratio = mean duration relative to inter-onset interval.
    if n >= 2:
        ioi = np.diff(times)
        ioi_pos = ioi[ioi > 0.02]
        med_ioi = float(np.median(ioi_pos)) if len(ioi_pos) else 0.25
    else:
        med_ioi = 0.25
    wave[8] = float(np.clip(np.mean(durs) / max(med_ioi * 2.0, 0.1), 0.0, 1.0))
    return wave, chroma


def _build_bar_grid(score, score_sec) -> list[dict]:
    """Build bar start ticks, start seconds, end seconds, time signature, and bar BPM."""
    tpq = max(int(score.ticks_per_quarter), 1)
    max_tick = max((int(t.end()) for t in score.tracks if len(t.notes)), default=tpq * 4)

    ts_list = sorted(
        [(int(t.time), f"{t.numerator}/{t.denominator}") for t in score.time_signatures],
        key=lambda x: x[0],
    )
    cur_ts = ts_list[0][1] if ts_list and ts_list[0][1] in TS_TO_ID else "4/4"
    ts_idx = 0

    tempos_tick = sorted([(int(t.time), float(t.qpm)) for t in score.tempos], key=lambda x: x[0])
    # Fallback piecewise tick->second map matching symusic's tempo changes.
    seg_ticks, seg_secs, seg_qpms = [0], [0.0], [tempos_tick[0][1] if tempos_tick else 120.0]
    for tt, qpm in tempos_tick:
        qpm = max(30.0, min(240.0, qpm))
        if tt > seg_ticks[-1]:
            dt_beats = (tt - seg_ticks[-1]) / tpq
            seg_secs.append(seg_secs[-1] + dt_beats * (60.0 / seg_qpms[-1]))
            seg_ticks.append(tt)
            seg_qpms.append(qpm)
        elif tt == seg_ticks[-1]:
            seg_qpms[-1] = qpm

    def tick_to_sec(tk: int) -> float:
        lo, hi = 0, len(seg_ticks) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if seg_ticks[mid] <= tk:
                lo = mid
            else:
                hi = mid - 1
        return seg_secs[lo] + ((tk - seg_ticks[lo]) / tpq) * (60.0 / seg_qpms[lo])

    bars: list[dict] = []
    tk = 0
    beat = 0.0
    while tk <= max_tick or not bars:
        while ts_idx < len(ts_list) and ts_list[ts_idx][0] <= tk:
            cand = ts_list[ts_idx][1]
            if cand in TS_TO_ID:
                cur_ts = cand
            ts_idx += 1
        num, den = (int(x) for x in cur_ts.split("/"))
        bar_beats = num * 4.0 / den
        bar_len_tk = int(round(bar_beats * tpq))
        t0 = tick_to_sec(tk)
        t1 = tick_to_sec(tk + bar_len_tk)
        bar_dur = max(t1 - t0, 1e-3)
        bar_bpm = max(30.0, min(240.0, bar_beats * 60.0 / bar_dur))
        bars.append({
            "tick0": tk,
            "tick1": tk + bar_len_tk,
            "t0": t0,
            "t1": t1,
            "beat0": beat,
            "bar_beats": bar_beats,
            "ts": cur_ts,
            "ts_id": TS_TO_ID[cur_ts],
            "bpm": bar_bpm,
            "bpm_bin": bpm_to_bin(bar_bpm),
        })
        tk += bar_len_tk
        beat += bar_beats
        if len(bars) >= 2048:
            break
    return bars


def encode_score(score, key: str | None = None, max_events: int | None = None) -> dict:
    """Convert a single-track piano symusic Score into structured dual-clock particles."""
    if not score.tracks or len(score.tracks[0].notes) == 0:
        raise ValueError("score has no piano notes")

    score_sec = score.to("second")
    track_t = score.tracks[0]
    track_s = score_sec.tracks[0]
    bars = _build_bar_grid(score, score_sec)
    bar_t0s = np.array([b["t0"] for b in bars], dtype=np.float64)

    # Collect raw CC64 / CC67 controls with 20ms debounce.
    cc64_raw = [(float(c.time), cc64_to_level(int(c.value))) for c in track_s.controls if c.number == 64]
    cc67_raw = [(float(c.time), 1 if int(c.value) >= 64 else 0) for c in track_s.controls if c.number == 67]
    cc64_ev = debounce_cc(cc64_raw, 0.020)
    cc67_ev = debounce_cc(cc67_raw, 0.020)

    # Gather notes in canonical order (onset_s, pitch), clamp to 88 keys.
    notes = []
    for nt, ns in zip(track_t.notes, track_s.notes):
        p = int(nt.pitch)
        if p < PIANO_PITCH[0] or p > PIANO_PITCH[1]:
            continue
        t_s = max(0.0, float(ns.time))
        d_s = max(0.025, float(ns.duration))
        v = int(nt.velocity)
        notes.append((t_s, p - PIANO_PITCH[0], d_s, v))
    if not notes:
        raise ValueError("no notes in piano pitch range A0..C8")
    notes.sort(key=lambda x: (x[0], x[1]))

    # Enforce physical mono-key non-overlap so cummax release tracking is exact.
    last_idx_for_pitch: dict[int, int] = {}
    notes_clamped = [[t, p, d, v] for t, p, d, v in notes]
    for i, (t, p, d, _) in enumerate(notes_clamped):
        prev = last_idx_for_pitch.get(p)
        if prev is not None:
            gap = t - notes_clamped[prev][0]
            if notes_clamped[prev][2] > gap:
                notes_clamped[prev][2] = max(0.02, gap)
        last_idx_for_pitch[p] = i

    pitches_arr = np.array([x[1] for x in notes_clamped], dtype=np.int16)
    times_arr = np.array([x[0] for x in notes_clamped], dtype=np.float64)
    voices_arr = assign_voices(pitches_arr, times_arr)

    # Assign notes to bars + dual clock (pos, micro_dt).
    note_items = []
    micro_offsets = []
    for i, (t_s, p, d_s, v) in enumerate(notes_clamped):
        bi = int(np.searchsorted(bar_t0s, t_s, side="right") - 1)
        bi = max(0, min(len(bars) - 1, bi))
        b = bars[bi]
        max_pos = TS_TICKS[b["ts"]] - 1
        rel_s = t_s - b["t0"]
        exact_tick = rel_s * (b["bpm"] / 60.0) * TICKS_PER_BEAT
        pos = int(round(max(0.0, min(float(max_pos), exact_tick))))
        grid_s = b["t0"] + (pos / TICKS_PER_BEAT) * (60.0 / b["bpm"])
        micro_dt = t_s - grid_s
        micro_b = micro_to_bin(micro_dt)
        micro_offsets.append(micro_dt)
        note_items.append((
            bi, pos, micro_b, p, int(voices_arr[i]), vel_to_bin(v), dur_to_bin(d_s),
            _pedal_at(cc64_ev, t_s), _pedal_at(cc67_ev, t_s), d_s, t_s,
        ))

    is_expr = detect_expressive(np.asarray(micro_offsets, dtype=np.float32))
    kid = key_to_id(key)

    # Standalone PEDAL particles only when pedal changes >= 15ms from any note onset.
    pedal_times = sorted({t for t, _ in cc64_ev} | {t for t, _ in cc67_ev})
    standalone_pedals = []
    for pt in pedal_times:
        idx = int(np.searchsorted(times_arr, pt))
        nearest = min(
            abs(pt - times_arr[idx]) if idx < len(times_arr) else 1e9,
            abs(pt - times_arr[idx - 1]) if idx > 0 else 1e9,
        )
        if nearest < 0.015:
            continue
        bi = max(0, min(len(bars) - 1, int(np.searchsorted(bar_t0s, pt, side="right") - 1)))
        b = bars[bi]
        max_pos = TS_TICKS[b["ts"]] - 1
        exact_tick = (pt - b["t0"]) * (b["bpm"] / 60.0) * TICKS_PER_BEAT
        pos = int(round(max(0.0, min(float(max_pos), exact_tick))))
        standalone_pedals.append((bi, pos, 15, _pedal_at(cc64_ev, pt), _pedal_at(cc67_ev, pt)))

    # Group events by bar and compute per-bar 10-d wave + 12-d chroma.
    notes_by_bar: dict[int, list] = {}
    for item in note_items:
        notes_by_bar.setdefault(item[0], []).append(item)
    peds_by_bar: dict[int, list] = {}
    for item in standalone_pedals:
        peds_by_bar.setdefault(item[0], []).append(item)

    first_bar = min(notes_by_bar) if notes_by_bar else 0
    last_bar = max(notes_by_bar) if notes_by_bar else 0
    used_bars = bars[first_bar:last_bar + 1]
    t_origin = used_bars[0]["t0"]
    beat_origin = used_bars[0]["beat0"]

    ev_rows: list[list[int]] = []
    ev_times: list[float] = []
    ev_beats: list[float] = []
    ev_bar_ids: list[int] = []
    bar_waves = np.zeros((len(used_bars), N_WAVE_AXES), dtype=np.float32)
    bar_chroma = np.zeros((len(used_bars), 12), dtype=np.float32)

    # BOS carries piece-level metadata (key, is_expressive, init ts, init bpm).
    ev_rows.append([T_BOS, 0, 15, used_bars[0]["bpm_bin"], used_bars[0]["ts_id"], int(is_expr), kid, 0, 0, 0, 0])
    ev_times.append(0.0)
    ev_beats.append(0.0)
    ev_bar_ids.append(0)

    cur_cc64, cur_cc67 = 0, 0
    for local_bi, orig_bi in enumerate(range(first_bar, last_bar + 1)):
        b = bars[orig_bi]
        b_t0 = b["t0"] - t_origin
        b_beat0 = b["beat0"] - beat_origin
        b_bpm = bin_to_bpm(b["bpm_bin"])
        ev_rows.append([T_BAR, 0, 15, b["bpm_bin"], b["ts_id"], 0, 0, 0, 0, cur_cc64, cur_cc67])
        ev_times.append(float(b_t0))
        ev_beats.append(float(b_beat0))
        ev_bar_ids.append(local_bi)

        # Merge notes and standalone pedal shifts canonically within the bar.
        bar_ev = []
        for ni in notes_by_bar.get(orig_bi, ()):
            _, pos, micro_b, p, voice, vb, db, c64, c67, _, _ = ni
            bar_ev.append((pos, micro_b, 0, p, [T_NOTE, pos, micro_b, 0, 0, voice, p, vb, db, c64, c67]))
        for pi in peds_by_bar.get(orig_bi, ()):
            _, pos, micro_b, c64, c67 = pi
            bar_ev.append((pos, micro_b, 1, 0, [T_PEDAL, pos, micro_b, 0, 0, 0, 0, 0, 0, c64, c67]))
        bar_ev.sort(key=lambda x: (x[0], x[1], x[2], x[3]))

        for pos, micro_b, _, _, row in bar_ev:
            cur_cc64, cur_cc67 = row[F_CC64], row[F_CC67]
            dt_beat = pos / TICKS_PER_BEAT
            t_ev = max(ev_times[-1], b_t0 + dt_beat * (60.0 / b_bpm) + bin_to_micro(micro_b))
            ev_rows.append(row)
            ev_times.append(float(t_ev))
            ev_beats.append(float(b_beat0 + dt_beat))
            ev_bar_ids.append(local_bi)

        bn = notes_by_bar.get(orig_bi, ())
        if bn:
            w, ch = _compute_bar_wave(
                pitches=np.array([x[3] for x in bn], dtype=np.int16),
                vels=np.array([x[5] for x in bn], dtype=np.float32),
                durs=np.array([x[9] for x in bn], dtype=np.float32),
                times=np.array([x[10] for x in bn], dtype=np.float64),
                bar_dur_s=max(b["t1"] - b["t0"], 0.25),
                cc64_vals=np.array([x[7] for x in bn], dtype=np.float32),
                bpm=b_bpm,
                key_id_val=kid,
            )
        else:
            w, ch = _compute_bar_wave(
                np.zeros(0, np.int16), np.zeros(0), np.zeros(0), np.zeros(0),
                max(b["t1"] - b["t0"], 0.25), np.zeros(0), b_bpm, kid,
            )
        bar_waves[local_bi] = w
        bar_chroma[local_bi] = ch

        if max_events is not None and len(ev_rows) >= max_events - 1:
            break

    ev_rows.append([T_EOS, 0, 15, 0, 0, 0, 0, 0, 0, cur_cc64, cur_cc67])
    ev_times.append(ev_times[-1])
    ev_beats.append(ev_beats[-1])
    ev_bar_ids.append(max(0, ev_bar_ids[-1]))

    return {
        "events": np.asarray(ev_rows, dtype=np.int16),
        "times_s": np.asarray(ev_times, dtype=np.float32),
        "beats": np.asarray(ev_beats, dtype=np.float32),
        "bar_ids": np.asarray(ev_bar_ids, dtype=np.int32),
        "bar_waves": bar_waves,
        "bar_chroma": bar_chroma,
        "is_expressive": is_expr,
    }


def decode_particles(events: np.ndarray, tpq: int = 480):
    """Reconstruct a single-track solo piano symusic Score from particle events."""
    from symusic import ControlChange, Note, Score, Tempo, TimeSignature, Track

    score = Score(tpq)
    piano = Track(name="piano", program=0, is_drum=False)

    cur_ts = TIME_SIGNATURES[0]
    cur_bpm = 120.0
    cur_beat0 = 0.0
    cur_t0 = 0.0
    has_bar = False
    last_cc64, last_cc67 = -1, -1

    def sec_to_tick_abs(t_s: float) -> int:
        # Use fixed 120bpm-equivalent? No, preserve bar-local exact musical beat position via bar BPM.
        return max(0, int(round(t_s * (tpq * 2.0))))

    # Reconstruct directly in ticks using per-bar tempo events (1000us/tick precision via fixed 120 BPM or per-bar).
    # Using a constant 120 BPM clock at tpq=480 gives 1.04ms resolution and exact performed micro-timing!
    # We still emit exact TimeSignature changes at bar starts.
    score.tempos.append(Tempo(0, 120.0))
    tick_per_sec = tpq * 2.0

    for row in np.asarray(events, dtype=np.int64):
        et = int(row[F_TYPE])
        if et in (T_PAD, T_BOS):
            continue
        if et == T_EOS:
            break
        if et == T_BAR:
            if has_bar:
                num, den = (int(x) for x in cur_ts.split("/"))
                bar_beats = num * 4.0 / den
                cur_t0 += bar_beats * (60.0 / cur_bpm)
                cur_beat0 += bar_beats
            ts_id = max(0, min(N_TS - 1, int(row[F_TS])))
            cur_ts = TIME_SIGNATURES[ts_id]
            cur_bpm = bin_to_bpm(int(row[F_BPM]))
            num, den = (int(x) for x in cur_ts.split("/"))
            score.time_signatures.append(TimeSignature(sec_to_tick_abs(cur_t0), num, den))
            has_bar = True
            c64, c67 = int(row[F_CC64]), int(row[F_CC67])
        elif et in (T_NOTE, T_PEDAL):
            if not has_bar:
                has_bar = True
                score.time_signatures.append(TimeSignature(0, 4, 4))
            pos = int(row[F_POS])
            micro_s = bin_to_micro(int(row[F_MICRO]))
            t_ev = max(0.0, cur_t0 + (pos / TICKS_PER_BEAT) * (60.0 / cur_bpm) + micro_s)
            tk = int(round(t_ev * tick_per_sec))
            c64, c67 = int(row[F_CC64]), int(row[F_CC67])
            if et == T_NOTE:
                pitch = int(max(PIANO_PITCH[0], min(PIANO_PITCH[1], PIANO_PITCH[0] + int(row[F_PITCH]))))
                vel = bin_to_vel(int(row[F_VEL]))
                dur_tk = max(12, int(round(bin_to_dur(int(row[F_DUR])) * tick_per_sec)))
                piano.notes.append(Note(tk, dur_tk, pitch, vel))
        else:
            continue

        if c64 != last_cc64:
            tk = sec_to_tick_abs(cur_t0) if et == T_BAR else tk
            piano.controls.append(ControlChange(tk, 64, level_to_cc64(c64)))
            last_cc64 = c64
        if c67 != last_cc67:
            tk = sec_to_tick_abs(cur_t0) if et == T_BAR else tk
            piano.controls.append(ControlChange(tk, 67, 127 if c67 else 0))
            last_cc67 = c67

    piano.sort()
    score.tracks.append(piano)
    if not score.time_signatures:
        score.time_signatures.append(TimeSignature(0, 4, 4))
    return score
