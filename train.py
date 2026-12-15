"""Training loop: AdamW, linear warmup + cosine decay, grad clipping 1.0, FP16 autocast + GradScaler,
gradient accumulation, gradient checkpointing, per-epoch safetensors checkpoints with full resume.

Loss: cross-entropy over discrete target tokens only. The model returns logits for discrete
positions only (prefix slots produce none), and targets equal to pad_id are ignored.
A non-finite LOSS aborts training with an error (it is never suppressed). GradScaler's normal
inf-gradient step skipping in FP16 is counted and logged per epoch.

Checkpoint layout (runs/<name>/ckpt_epXXX/):
  model.safetensors     model weights
  optim.safetensors     AdamW state tensors + RNG states
  state.json            epoch/step, optimizer param_groups, scheduler, GradScaler, config
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader

from common import PROC, ROOT
from dataset import TokenDataset, seed_worker
from model import ModelConfig, MusicTransformer


# ---------------------------------------------------------------- building blocks
def model_config_from_data(proc_dir=PROC, **over) -> ModelConfig:
    info = json.loads((proc_dir / "vocab_info.json").read_text())
    return ModelConfig(vocab_size=info["vocab_size"], pad_id=info["pad_id"], **over)


def lm_loss(logits: torch.Tensor, tgt: torch.Tensor, pad_id: int, reduction: str = "mean"):
    return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), tgt.reshape(-1),
                           ignore_index=pad_id, reduction=reduction)


def make_optimizer(model: torch.nn.Module, lr: float, wd: float):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (decay if p.ndim >= 2 and "emb" not in n else no_decay).append(p)
    # embeddings / norms / biases / null embedding: no weight decay
    groups = [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8,
                             fused=torch.cuda.is_available())


def make_scheduler(opt, warmup: int, total: int, min_ratio: float = 0.1):
    def f(step):
        if step < warmup:
            return (step + 1) / max(1, warmup)
        prog = min(1.0, (step - warmup) / max(1, total - warmup))
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * prog))
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def check_finite(loss: torch.Tensor, where: str):
    if not torch.isfinite(loss):
        raise FloatingPointError(f"non-finite loss ({loss.item()}) at {where}; aborting instead of masking it")


# ---------------------------------------------------------------- checkpointing
def save_checkpoint(d: Path, model, opt, sched, scaler, meta: dict):
    d.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().contiguous().cpu() for k, v in model.state_dict().items()},
              str(d / "model.safetensors"))
    osd = opt.state_dict()
    tensors, scalars = {}, []
    for pid, st in osd["state"].items():
        for k, v in st.items():
            key = f"state.{pid}.{k}"
            if torch.is_tensor(v):
                if v.ndim == 0:
                    scalars.append(key)
                    v = v.reshape(1)
                tensors[key] = v.detach().contiguous().cpu()
            else:
                raise TypeError(f"unexpected non-tensor optimizer state {key}")
    tensors["rng.torch"] = torch.get_rng_state()
    if torch.cuda.is_available():
        tensors["rng.cuda"] = torch.cuda.get_rng_state()
    save_file(tensors, str(d / "optim.safetensors"))
    state = dict(meta)
    state.update({"param_groups": osd["param_groups"], "scalar_keys": scalars,
                  "scheduler": sched.state_dict(),  # lr_lambdas are plain functions -> stored as None
                  "scaler": scaler.state_dict(), "rng_numpy": np.random.get_state()[1].tolist(),
                  "rng_python": repr(random.getstate())})
    (d / "state.json").write_text(json.dumps(state, indent=1))


def load_checkpoint(d: Path, model, opt=None, sched=None, scaler=None) -> dict:
    model.load_state_dict(load_file(str(d / "model.safetensors")))
    state = json.loads((d / "state.json").read_text())
    if opt is not None:
        tens = load_file(str(d / "optim.safetensors"))
        scal = set(state["scalar_keys"])
        st: dict = {}
        for k, v in tens.items():
            if not k.startswith("state."):
                continue
            _, pid, name = k.split(".", 2)
            st.setdefault(int(pid), {})[name] = v.reshape(()) if k in scal else v
        opt.load_state_dict({"state": st, "param_groups": state["param_groups"]})
        torch.set_rng_state(tens["rng.torch"])
        if "rng.cuda" in tens and torch.cuda.is_available():
            torch.cuda.set_rng_state(tens["rng.cuda"])
    if sched is not None:
        sched.load_state_dict(state["scheduler"])
    if scaler is not None:
        scaler.load_state_dict(state["scaler"])
    return state


# ---------------------------------------------------------------- crash-proof helpers
class EpochSampler(torch.utils.data.Sampler):
    """Deterministic per-epoch shuffle (seed, epoch) that can start part-way through an epoch,
    so a mid-epoch resume continues with exactly the windows that were not yet seen."""

    def __init__(self, n: int, seed: int):
        self.n, self.seed, self.epoch, self.start = n, seed, 0, 0

    def set_epoch(self, epoch: int, start: int = 0):
        self.epoch, self.start = epoch, start

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed * 1_000_003 + self.epoch)
        return iter(torch.randperm(self.n, generator=g)[self.start:].tolist())

    def __len__(self):
        return self.n - self.start


def atomic_save(final: Path, model, opt, sched, scaler, meta: dict):
    """Write to <name>.tmp, then swap into place. A crash at any moment leaves either the previous
    complete checkpoint or the new complete one (as <name> or <name>.old), never a partial one."""
    tmp = final.with_name(final.name + ".tmp")
    old = final.with_name(final.name + ".old")
    if tmp.exists():
        shutil.rmtree(tmp)
    save_checkpoint(tmp, model, opt, sched, scaler, meta)
    if old.exists():
        shutil.rmtree(old)
    if final.exists():
        os.replace(final, old)
    os.replace(tmp, final)
    if old.exists():
        shutil.rmtree(old)


def find_latest(run_dir: Path) -> Path | None:
    """Most advanced complete checkpoint (by optimizer step; an epoch-end checkpoint wins a tie)."""
    best, key = None, None
    for d in run_dir.glob("ckpt_*"):
        if d.name.endswith(".tmp") or not d.is_dir():
            continue
        if not all((d / f).exists() for f in ("model.safetensors", "optim.safetensors", "state.json")):
            continue
        try:
            st = json.loads((d / "state.json").read_text())
        except json.JSONDecodeError:
            continue
        k = (st["step"], bool(st.get("epoch_complete", True)))
        if key is None or k > key:
            best, key = d, k
    return best


# ---------------------------------------------------------------- eval
@torch.no_grad()
def evaluate(model, loader, pad_id, dev, max_batches=None):
    model.eval()
    tot, n = 0.0, 0
    for b, (inp, tgt, clap, has_text) in enumerate(loader):
        if max_batches is not None and b >= max_batches:
            break
        inp, tgt, clap = inp.to(dev, non_blocking=True), tgt.to(dev, non_blocking=True), clap.to(dev)
        null = ~has_text.to(dev)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(inp, clap, cond_drop=False, null_mask=null)
        loss = lm_loss(logits, tgt, pad_id, reduction="sum")
        check_finite(loss, "validation")
        tot += loss.item()
        n += int((tgt != pad_id).sum())
    model.train()
    return tot / max(n, 1)


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="v1")
    p.add_argument("--proc", default=str(PROC), help="preprocessed data folder (v1: data/processed, piano: data/processed_piano)")
    p.add_argument("--text_only", action="store_true", help="train only on sequences that have text (stage 2)")
    p.add_argument("--init_from", default=None, help="start from these model weights (fresh optimizer/schedule), e.g. a stage-1 checkpoint")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--micro_batch", type=int, default=16)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--wd", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--max_len", type=int, default=1024)
    p.add_argument("--n_layers", type=int, default=8)
    p.add_argument("--d_model", type=int, default=512)
    p.add_argument("--n_heads", type=int, default=8)
    p.add_argument("--ffn_hidden", type=int, default=1024)
    p.add_argument("--n_prefix", type=int, default=8)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--cond_drop", type=float, default=0.10)
    p.add_argument("--grad_ckpt", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit_train", type=int, default=None)
    p.add_argument("--val_batches", type=int, default=None)
    p.add_argument("--max_steps", type=int, default=None, help="stop after this many optimizer steps (debug)")
    p.add_argument("--stop_after_epochs", type=int, default=None,
                   help="run only this many epochs in this session (LR schedule still spans --epochs; resume later)")
    p.add_argument("--eval_every", type=int, default=1000, help="mid-epoch val check every N optimizer steps (0=off)")
    p.add_argument("--eval_batches", type=int, default=60, help="val batches used by the mid-epoch check")
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--save_every", type=int, default=250,
                   help="write the resumable ckpt_latest every N optimizer steps (0=off)")
    p.add_argument("--resume", default=None, help="checkpoint dir, or 'latest' (most advanced complete one)")
    p.add_argument("--seed", type=int, default=1234)
    a = p.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available; this training script requires the GPU")
    dev = torch.device("cuda")
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    run_dir = ROOT / "runs" / a.run
    run_dir.mkdir(parents=True, exist_ok=True)
    proc_dir = Path(a.proc)
    cfg = model_config_from_data(proc_dir, d_model=a.d_model, n_layers=a.n_layers, n_heads=a.n_heads,
                                 ffn_hidden=a.ffn_hidden, max_seq_len=a.max_len, n_prefix=a.n_prefix,
                                 dropout=a.dropout, cond_drop_prob=a.cond_drop)
    model = MusicTransformer(cfg).to(dev)
    model.gradient_checkpointing = a.grad_ckpt
    if a.init_from:
        if a.resume:
            raise SystemExit("--init_from starts a new run; use --resume to continue an existing one")
        src = json.loads((Path(a.init_from) / "state.json").read_text())["model_config"]
        if src != cfg.to_dict() and {k: v for k, v in src.items() if k not in ("dropout", "cond_drop_prob")} != \
                {k: v for k, v in cfg.to_dict().items() if k not in ("dropout", "cond_drop_prob")}:
            raise SystemExit(f"--init_from architecture differs from this run's: {src} vs {cfg.to_dict()}")
        model.load_state_dict(load_file(str(Path(a.init_from) / "model.safetensors")))
        print(f"[init] weights from {a.init_from}", flush=True)
    (run_dir / "config.json").write_text(json.dumps({"model": cfg.to_dict(), "train": vars(a)}, indent=1))
    print(f"[model] {model.num_params()/1e6:.2f}M params | {cfg}", flush=True)

    train_ds = TokenDataset("train", a.max_len, train=True, limit=a.limit_train, proc_dir=proc_dir,
                            text_only=a.text_only)
    val_ds = TokenDataset("val", a.max_len, train=False, proc_dir=proc_dir, text_only=a.text_only)
    sampler = EpochSampler(len(train_ds), a.seed)
    train_dl = DataLoader(train_ds, batch_size=a.micro_batch, sampler=sampler, drop_last=True,
                          num_workers=a.workers, pin_memory=True, worker_init_fn=seed_worker,
                          persistent_workers=a.workers > 0)
    val_dl = DataLoader(val_ds, batch_size=a.micro_batch, shuffle=False, num_workers=a.workers,
                        pin_memory=True, persistent_workers=a.workers > 0)
    micro_per_epoch = len(train_ds) // a.micro_batch
    steps_per_epoch = micro_per_epoch // a.accum
    total_steps = steps_per_epoch * a.epochs
    if a.max_steps:
        total_steps = min(total_steps, a.max_steps)
    print(f"[data] train {len(train_ds)} seqs, val {len(val_ds)} seqs, {steps_per_epoch} opt steps/epoch, "
          f"effective batch {a.micro_batch*a.accum}, total {total_steps} steps", flush=True)

    opt = make_optimizer(model, a.lr, a.wd)
    sched = make_scheduler(opt, a.warmup, total_steps)
    scaler = torch.amp.GradScaler("cuda")
    start_epoch, step, resume_micro = 0, 0, 0
    acc0 = {"ep_loss": 0.0, "ep_tok": 0, "skipped": 0, "ep_seconds": 0.0}
    if a.resume:
        rd = find_latest(run_dir) if a.resume == "latest" else Path(a.resume)
        if rd is None:
            raise FileNotFoundError(f"no complete checkpoint in {run_dir}")
        st = load_checkpoint(rd, model, opt, sched, scaler)
        step = st["step"]
        if st.get("epoch_complete", True):
            start_epoch = st["epoch"] + 1
        else:
            start_epoch, resume_micro = st["epoch"], st["micro_in_epoch"]
            acc0 = st["accumulators"]
            if st.get("micro_batch") != a.micro_batch or st.get("accum") != a.accum:
                raise RuntimeError("mid-epoch resume needs the same --micro_batch/--accum as the checkpoint "
                                   f"({st.get('micro_batch')}x{st.get('accum')})")
        print(f"[resume] from {rd}: epoch {start_epoch}, step {step}, "
              f"micro-batches already done in this epoch: {resume_micro}", flush=True)

    metrics_f = open(run_dir / "metrics.jsonl", "a", encoding="utf8")
    pad = cfg.pad_id
    model.train()
    done = False
    end_epoch = a.epochs if a.stop_after_epochs is None else min(a.epochs, start_epoch + a.stop_after_epochs)

    def snapshot(epoch, micro_done, acc, complete, extra=None):
        meta = {"epoch": epoch, "step": step, "epoch_complete": complete, "micro_in_epoch": micro_done,
                "micro_batch": a.micro_batch, "accum": a.accum, "accumulators": acc,
                "model_config": cfg.to_dict(), "proc_dir": str(proc_dir), "saved_at": time.time()}
        if extra:
            meta.update(extra)
        return meta

    for epoch in range(start_epoch, end_epoch):
        torch.cuda.reset_peak_memory_stats()
        t_ep = time.time()
        first = epoch == start_epoch and resume_micro > 0
        micro0 = resume_micro if first else 0
        acc = dict(acc0) if first else {"ep_loss": 0.0, "ep_tok": 0, "skipped": 0, "ep_seconds": 0.0}
        committed = dict(acc)          # accumulators as of the last completed optimizer step
        committed_micro = micro0
        sampler.set_epoch(epoch, start=micro0 * a.micro_batch)
        win_loss, win_tok, t_win = 0.0, 0, time.time()
        opt.zero_grad(set_to_none=True)
        try:
            for it, (inp, tgt, clap, has_text) in enumerate(train_dl, start=micro0):
                inp = inp.to(dev, non_blocking=True)
                tgt = tgt.to(dev, non_blocking=True)
                clap = clap.to(dev, non_blocking=True)
                null = ~has_text.to(dev, non_blocking=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(inp, clap, null_mask=null)
                loss = lm_loss(logits, tgt, pad)
                check_finite(loss, f"epoch {epoch} iter {it}")
                scaler.scale(loss / a.accum).backward()
                ntok = int((tgt != pad).sum())
                acc["ep_loss"] += loss.item() * ntok; acc["ep_tok"] += ntok
                win_loss += loss.item() * ntok; win_tok += ntok
                if (it + 1) % a.accum != 0:
                    continue
                scaler.unscale_(opt)
                gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scale_before = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale() < scale_before:
                    acc["skipped"] += 1  # inf/nan grads -> GradScaler skipped the step and lowered the scale
                else:
                    sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                committed_micro = it + 1
                committed = dict(acc)
                committed["ep_seconds"] = acc0["ep_seconds"] * first + (time.time() - t_ep)
                if step % a.log_every == 0:
                    dt = time.time() - t_win
                    print(f"ep {epoch} step {step}/{total_steps} loss {win_loss/win_tok:.4f} "
                          f"gnorm {gnorm.item():.3f} lr {sched.get_last_lr()[0]:.2e} "
                          f"tok/s {win_tok/dt:.0f} scale {scaler.get_scale():.0f} "
                          f"vram_peak {torch.cuda.max_memory_allocated()/2**30:.2f}GB", flush=True)
                    win_loss, win_tok, t_win = 0.0, 0, time.time()
                if a.eval_every and step % a.eval_every == 0:
                    vl = evaluate(model, val_dl, pad, dev, a.eval_batches)
                    print(f"[val-check] step {step} val_loss {vl:.4f} ppl {math.exp(vl):.2f} "
                          f"(first {a.eval_batches} val batches)", flush=True)
                    metrics_f.write(json.dumps({"epoch": epoch, "step": step, "val_check_loss": vl,
                                                "val_check_batches": a.eval_batches}) + "\n"); metrics_f.flush()
                    t_win = time.time()
                if a.save_every and step % a.save_every == 0:
                    t_s = time.time()
                    atomic_save(run_dir / "ckpt_latest", model, opt, sched, scaler,
                                snapshot(epoch, committed_micro, committed, False))
                    print(f"[ckpt] saved ckpt_latest at step {step} (epoch {epoch}, "
                          f"{committed_micro}/{micro_per_epoch} micro-batches, {time.time()-t_s:.1f}s)", flush=True)
                    t_win += time.time() - t_s
                if a.max_steps and step >= a.max_steps:
                    done = True
                    break
        except KeyboardInterrupt:
            atomic_save(run_dir / "ckpt_latest", model, opt, sched, scaler,
                        snapshot(epoch, committed_micro, committed, False))
            print(f"[ckpt] interrupted: saved ckpt_latest at step {step} "
                  f"({committed_micro}/{micro_per_epoch} micro-batches); resume with --resume latest", flush=True)
            metrics_f.close()
            raise SystemExit(130)
        acc = committed
        if committed_micro < steps_per_epoch * a.accum:   # stopped early (--max_steps): not an epoch end
            atomic_save(run_dir / "ckpt_latest", model, opt, sched, scaler,
                        snapshot(epoch, committed_micro, committed, False))
            print(f"[ckpt] stopped at step {step} mid-epoch: saved ckpt_latest "
                  f"({committed_micro}/{micro_per_epoch} micro-batches)", flush=True)
            break
        dt = acc["ep_seconds"]
        train_loss = acc["ep_loss"] / max(acc["ep_tok"], 1)
        val_loss = evaluate(model, val_dl, pad, dev, a.val_batches)
        rec = {"epoch": epoch, "step": step, "train_loss": train_loss, "val_loss": val_loss,
               "val_ppl": math.exp(val_loss), "train_ppl": math.exp(train_loss),
               "tokens_per_sec": acc["ep_tok"] / max(dt, 1e-9), "epoch_seconds": dt,
               "skipped_steps": acc["skipped"], "lr": sched.get_last_lr()[0], "resumed_mid_epoch": bool(first),
               "peak_vram_allocated_gb": torch.cuda.max_memory_allocated() / 2**30,
               "peak_vram_reserved_gb": torch.cuda.max_memory_reserved() / 2**30}
        print("[epoch]", json.dumps(rec), flush=True)
        metrics_f.write(json.dumps(rec) + "\n"); metrics_f.flush()
        atomic_save(run_dir / f"ckpt_ep{epoch:03d}", model, opt, sched, scaler,
                    snapshot(epoch, committed_micro, acc, True, {"metrics": rec}))
        print(f"[ckpt] saved ckpt_ep{epoch:03d} at step {step}", flush=True)
        if done:
            break
    metrics_f.close()


if __name__ == "__main__":
    main()
