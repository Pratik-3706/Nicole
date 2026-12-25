"""Memory-mapped dataset for structured piano particles, waves, and text embeddings."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from core.common import PROC
from core.particles import F_TYPE, N_BAR_TARGET, N_FIELDS, N_WAVE_AXES, T_BAR, T_PAD


class ParticleDataset(Dataset):
    """Serves bar-aligned event-particle windows with emotion waves and Flan-T5/CLAP text features."""

    def __init__(
        self,
        split: str,
        max_len: int = 2048,
        train: bool = True,
        limit: int | None = None,
        proc_dir: Path = PROC,
        text_only: bool = False,
        wave_drop_prob: float = 0.20,
        axis_drop_prob: float = 0.30,
    ):
        self.split = split
        self.max_len = max_len
        self.train = train
        self.proc = Path(proc_dir)
        self.wave_drop_prob = wave_drop_prob
        self.axis_drop_prob = axis_drop_prob

        info = json.loads((self.proc / "vocab_info.json").read_text())
        self.d_t5 = int(info["d_t5"])
        self.t5_len = int(info["t5_len"])

        # Index columns: (ev_off, ev_len, wave_off, n_bars, n_texts, text_start, transpose, is_expr)
        self.index = np.load(self.proc / f"{split}_index.npy")
        self.text_ids = np.load(self.proc / f"{split}_text_ids.npy")
        if text_only:
            self.index = self.index[self.index[:, 4] > 0]
        if limit is not None:
            self.index = self.index[:limit]

        self._ev = None
        self._times = None
        self._bar_idx = None
        self._waves = None
        self._t5 = None
        self._t5_mask = None
        self._clap = None
        self._rng = np.random.default_rng()

    def _open(self) -> None:
        if self._ev is None:
            self._ev = np.memmap(self.proc / f"{self.split}_events.bin", dtype=np.int16, mode="r").reshape(-1, N_FIELDS)
            self._times = np.memmap(self.proc / f"{self.split}_times.bin", dtype=np.float32, mode="r").reshape(-1, 2)
            self._bar_idx = np.memmap(self.proc / f"{self.split}_bar_idx.bin", dtype=np.int32, mode="r")
            self._waves = np.memmap(self.proc / f"{self.split}_waves.bin", dtype=np.float16, mode="r").reshape(-1, N_BAR_TARGET)
            self._t5 = np.load(self.proc / f"{self.split}_text_t5.npy", mmap_mode="r")
            self._t5_mask = np.load(self.proc / f"{self.split}_text_t5_mask.npy", mmap_mode="r")
            self._clap = np.load(self.proc / f"{self.split}_text_clap.npy", mmap_mode="r")

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int):
        self._open()
        ev_off, ev_len, wave_off, n_bars, n_txt, txt_start, _, is_expr = (int(x) for x in self.index[i])
        seq_ev = self._ev[ev_off:ev_off + ev_len]
        seq_tb = self._times[ev_off:ev_off + ev_len]
        seq_bi = self._bar_idx[ev_off:ev_off + ev_len]
        piece_waves = np.asarray(self._waves[wave_off:wave_off + n_bars], dtype=np.float32)

        L = self.max_len
        if ev_len <= L:
            start = 0
        elif self.train:
            # Start at a random BAR boundary (keeping BOS at slot 0).
            bar_pos = np.flatnonzero(seq_ev[:, F_TYPE] == T_BAR)
            valid_starts = bar_pos[bar_pos <= ev_len - min(L, ev_len // 2)]
            if len(valid_starts) > 1:
                start = int(self._rng.choice(valid_starts))
            else:
                start = 0
        else:
            start = 0

        bos_ev = seq_ev[0:1]
        if start == 0:
            take = min(L, ev_len)
            win_ev = np.asarray(seq_ev[:take], dtype=np.int64)
            win_tb = np.asarray(seq_tb[:take], dtype=np.float32)
            win_bi = np.asarray(seq_bi[:take], dtype=np.int64)
        else:
            body_cap = L - 1
            body_ev = seq_ev[start:start + body_cap]
            body_tb = seq_tb[start:start + body_cap]
            body_bi = seq_bi[start:start + body_cap]
            win_ev = np.concatenate([bos_ev, body_ev], axis=0).astype(np.int64)
            win_tb = np.concatenate([body_tb[0:1], body_tb], axis=0).astype(np.float32)
            win_bi = np.concatenate([body_bi[0:1], body_bi], axis=0).astype(np.int64)

        cur_len = len(win_ev)
        # Re-zero window clocks so dual-clock phases stay bounded and exact.
        win_t = win_tb[:, 0] - win_tb[0, 0]
        win_b = win_tb[:, 1] - win_tb[0, 1]

        ev_out = np.zeros((L, N_FIELDS), dtype=np.int64)
        ev_out[:, F_TYPE] = T_PAD
        ev_out[:cur_len] = win_ev

        t_out = np.zeros(L, dtype=np.float32)
        b_out = np.zeros(L, dtype=np.float32)
        t_out[:cur_len] = np.maximum(0.0, win_t)
        b_out[:cur_len] = np.maximum(0.0, win_b)

        bi_clamped = np.clip(win_bi, 0, max(0, n_bars - 1))
        wave_full = piece_waves[bi_clamped]  # [cur_len, 22]
        wave_e = np.zeros((L, N_WAVE_AXES), dtype=np.float32)
        wave_e[:cur_len] = wave_full[:, :N_WAVE_AXES]

        # Wave dropout during training teaches the model to generate unguided too.
        if self.train and self.wave_drop_prob > 0:
            if self._rng.random() < self.wave_drop_prob:
                wave_e.fill(0.5)
            elif self.axis_drop_prob > 0:
                drop = self._rng.random(N_WAVE_AXES) < self.axis_drop_prob
                wave_e[:, drop] = 0.5

        next_bi = np.clip(win_bi + 1, 0, max(0, n_bars - 1))
        next_bar_target = np.zeros((L, N_BAR_TARGET), dtype=np.float32)
        next_bar_target[:cur_len] = piece_waves[next_bi]
        bar_mask = np.zeros(L, dtype=np.bool_)
        bar_mask[:cur_len] = (win_ev[:, F_TYPE] == T_BAR) & (win_bi < n_bars - 1)

        phi = np.zeros(L, dtype=np.float32)
        phi[:cur_len] = bi_clamped / max(1, n_bars - 1)

        if n_txt > 0:
            k = int(self._rng.integers(n_txt)) if self.train else 0
            tid = int(self.text_ids[txt_start + k])
            t5 = np.asarray(self._t5[tid], dtype=np.float32)
            t5_mask = np.asarray(self._t5_mask[tid], dtype=np.bool_)
            clap = np.asarray(self._clap[tid], dtype=np.float32)
            has_text = True
        else:
            t5 = np.zeros((self.t5_len, self.d_t5), dtype=np.float32)
            t5_mask = np.zeros(self.t5_len, dtype=np.bool_)
            clap = np.zeros(512, dtype=np.float32)
            has_text = False

        return (
            torch.from_numpy(ev_out),
            torch.from_numpy(t_out),
            torch.from_numpy(b_out),
            torch.from_numpy(wave_e),
            torch.from_numpy(next_bar_target),
            torch.from_numpy(bar_mask),
            torch.from_numpy(phi),
            torch.from_numpy(t5),
            torch.from_numpy(t5_mask),
            torch.from_numpy(clap),
            torch.tensor(has_text, dtype=torch.bool),
            torch.tensor(bool(is_expr), dtype=torch.bool),
        )


def seed_worker(worker_id: int) -> None:
    """Give each DataLoader worker its own RNG."""
    wi = torch.utils.data.get_worker_info()
    wi.dataset._rng = np.random.default_rng(wi.seed % (2**32))
