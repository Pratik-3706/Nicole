"""Memory-mapped dataset over preprocessed token streams + CLAP embeddings.

Nothing is loaded into RAM up front: tokens/embeddings are np.memmap views opened lazily in
each DataLoader worker (only the small (N,3) index array is in memory).

Two sampling modes:
  coverage (default)  every piece contributes ceil(body_len / window_body) windows, so one epoch
                      covers (almost) every token once. Window k of a piece starts at the first
                      Bar token at/after k*window_body (train: offset jittered by up to half a
                      window, so window boundaries move every epoch). Window 0 always starts at
                      the beginning of the piece. Validation uses no jitter -> deterministic.
  piece               one window per piece (random bar-aligned start, piece start with prob p_start).

Every window is   BOS META... META_END  + a contiguous slice of the piece's REMI tokens,
so the metadata block is always visible regardless of where the window starts.

Each item returns:
  inp  (L,)  int64   BOS META... midi...      (padded with pad_id)
  tgt  (L,)  int64   next-token targets       (pad_id where there is no target -> ignored)
  clap (512,) float32
  has_text () bool   False -> the model must use its null embedding (no matching text exists)

Profiles (read from vocab_info.json):
  v1     one caption embedding per piece (index rows: offset, length, meta_len)
  piano  BPE ids; index rows add (n_texts, text_start, transpose); a sequence may have several
         text variants (train: one picked at random per access, eval: the first) or none.
"""
from __future__ import annotations

import json

import numpy as np
import torch
from torch.utils.data import Dataset

from common import PROC


class TokenDataset(Dataset):
    def __init__(self, split: str, max_len: int = 1024, train: bool = True, mode: str = "coverage",
                 p_start: float = 0.25, limit: int | None = None, proc_dir=PROC, text_only: bool = False):
        if mode not in ("coverage", "piece"):
            raise ValueError(mode)
        self.split, self.max_len, self.train, self.mode, self.p_start = split, max_len, train, mode, p_start
        self.proc = proc_dir
        info = json.loads((proc_dir / "vocab_info.json").read_text())
        self.pad_id, self.bar_id, self.eos_id = info["pad_id"], info["bar_id"], info["eos_id"]
        self.profile = info.get("profile", "v1")
        self.bar_ids = np.asarray(info.get("bar_start_ids", [self.bar_id]), dtype=np.int64)
        self.index = np.load(proc_dir / f"{split}_index.npy")
        if self.profile == "piano":
            self.text_ids = np.load(proc_dir / f"{split}_text_ids.npy")
        if text_only:
            if self.profile != "piano":
                raise ValueError("text_only needs the piano profile (v1 pieces all have text)")
            self.index = self.index[self.index[:, 3] > 0]
        if limit is not None:
            self.index = self.index[:limit]
        if mode == "coverage":
            body = self.index[:, 1] - self.index[:, 2]               # tokens after the metadata block
            per = (self.max_len + 1) - self.index[:, 2]              # body tokens per window
            n_win = np.maximum(1, np.ceil(body / per)).astype(np.int64)
            self.items = np.repeat(np.arange(len(self.index)), n_win)
            self.win_k = np.concatenate([np.arange(n) for n in n_win]) if len(n_win) else np.zeros(0, np.int64)
        else:
            self.items = np.arange(len(self.index))
            self.win_k = np.zeros(len(self.index), dtype=np.int64)
        self._tok = None
        self._clap = None
        self._rng = np.random.default_rng()

    def _open(self):
        if self._tok is None:
            self._tok = np.memmap(self.proc / f"{self.split}_tokens.bin", dtype=np.uint16, mode="r")
            if self.profile == "piano":
                self._clap = np.load(self.proc / f"{self.split}_text_clap.npy", mmap_mode="r")
            else:
                self._clap = np.load(self.proc / f"{self.split}_clap.npy", mmap_mode="r")
                if self._clap.shape[0] < len(self.index):
                    raise RuntimeError(f"{self.split}: {self._clap.shape[0]} CLAP rows < {len(self.index)} sequences")

    def __len__(self):
        return len(self.items)

    def _start_for(self, seq, meta_len: int, length: int, k: int, body_len: int) -> int:
        if self.mode == "piece":
            if self.train and self._rng.random() >= self.p_start:
                body = np.asarray(seq[meta_len:max(meta_len + 1, length - 32)])
                bars = np.flatnonzero(np.isin(body, self.bar_ids)) + meta_len
                if len(bars) > 1:
                    return int(self._rng.choice(bars))
            return meta_len
        if k == 0:
            return meta_len
        target = meta_len + k * body_len
        if self.train:
            target += int(self._rng.integers(-(body_len // 2), body_len // 2 + 1))
        target = int(np.clip(target, meta_len, max(meta_len, length - 64)))
        look = np.asarray(seq[target:min(length, target + body_len)])
        nxt = np.flatnonzero(np.isin(look, self.bar_ids))
        if len(nxt):
            return target + int(nxt[0])
        prev = np.flatnonzero(np.isin(np.asarray(seq[meta_len:target]), self.bar_ids))
        return meta_len + int(prev[-1]) if len(prev) else target

    def window(self, j: int) -> np.ndarray:
        """Token window (at most max_len+1 tokens, so inp/tgt are max_len) for item j."""
        self._open()
        i, k = int(self.items[j]), int(self.win_k[j])
        off, length, meta_len = (int(x) for x in self.index[i][:3])
        seq = self._tok[off:off + length]
        need = self.max_len + 1
        if length <= need:
            return np.asarray(seq, dtype=np.int64)
        body_len = need - meta_len
        start = self._start_for(seq, meta_len, length, k, body_len)
        head = np.asarray(seq[:meta_len], dtype=np.int64)
        body = np.asarray(seq[start:start + body_len], dtype=np.int64)
        return np.concatenate([head, body])

    def piece_of(self, j: int) -> int:
        return int(self.items[j])

    def __getitem__(self, j):
        w = self.window(j)
        L = self.max_len
        inp = np.full(L, self.pad_id, dtype=np.int64)
        tgt = np.full(L, self.pad_id, dtype=np.int64)
        n = len(w) - 1
        inp[:n] = w[:-1]
        tgt[:n] = w[1:]
        i = int(self.items[j])
        if self.profile == "piano":
            n_txt, start = int(self.index[i][3]), int(self.index[i][4])
            if n_txt:
                k = int(self._rng.integers(n_txt)) if self.train else 0
                clap = np.asarray(self._clap[int(self.text_ids[start + k])], dtype=np.float32)
            else:
                clap = np.zeros(512, dtype=np.float32)
            has_text = n_txt > 0
        else:
            clap = np.asarray(self._clap[i], dtype=np.float32)
            has_text = True
        return torch.from_numpy(inp), torch.from_numpy(tgt), torch.from_numpy(clap), torch.tensor(has_text)


def seed_worker(worker_id: int):
    """DataLoader worker_init_fn: independent window RNG per worker (picklable on Windows)."""
    wi = torch.utils.data.get_worker_info()
    wi.dataset._rng = np.random.default_rng(wi.seed % (2**32))
