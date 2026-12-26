"""Training loop for Nicole LXM 1.0 (BF16/FP16 AMP, atomic resumable checkpoints)."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from core.common import PROC, ROOT
from core.dataset import ParticleDataset, seed_worker
from core.model import ModelConfig, NicoleModel


def make_optimizer(model: torch.nn.Module, lr: float, wd: float):
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_no_decay = param.ndim < 2 or "emb" in name or "norm" in name or "bias" in name or "null_" in name
        (no_decay if is_no_decay else decay).append(param)
    groups = [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8, fused=torch.cuda.is_available())


def make_scheduler(opt, warmup: int, total: int, min_ratio: float = 0.1):
    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(1, warmup)
        prog = min(1.0, (step - warmup) / max(1, total - warmup))
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * prog))

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)


def check_finite(loss: torch.Tensor, where: str) -> None:
    if not torch.isfinite(loss):
        raise FloatingPointError(f"non-finite loss ({loss.item()}) at {where}")


def save_checkpoint(d: Path, model, opt, sched, scaler, meta: dict) -> None:
    d.mkdir(parents=True, exist_ok=True)
    raw = model._orig_mod if hasattr(model, "_orig_mod") else model
    save_file({k: v.detach().contiguous().cpu() for k, v in raw.state_dict().items()}, str(d / "model.safetensors"))

    osd = opt.state_dict()
    tensors, scalars = {}, []
    for pid, st in osd["state"].items():
        for k, v in st.items():
            key = f"state.{pid}.{k}"
            if not torch.is_tensor(v):
                raise TypeError(f"unexpected non-tensor optimizer state {key}")
            if v.ndim == 0:
                scalars.append(key)
                v = v.reshape(1)
            tensors[key] = v.detach().contiguous().cpu()
    tensors["rng.torch"] = torch.get_rng_state()
    if torch.cuda.is_available():
        tensors["rng.cuda"] = torch.cuda.get_rng_state()
    save_file(tensors, str(d / "optim.safetensors"))

    state = dict(meta)
    state.update({
        "param_groups": osd["param_groups"],
        "scalar_keys": scalars,
        "scheduler": sched.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "rng_numpy": np.random.get_state()[1].tolist(),
        "rng_python": repr(random.getstate()),
    })
    (d / "state.json").write_text(json.dumps(state, indent=1))


def load_checkpoint(d: Path, model, opt=None, sched=None, scaler=None) -> dict:
    raw = model._orig_mod if hasattr(model, "_orig_mod") else model
    raw.load_state_dict(load_file(str(d / "model.safetensors")))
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
    if scaler is not None and state.get("scaler") is not None:
        scaler.load_state_dict(state["scaler"])
    return state


class EpochSampler(torch.utils.data.Sampler):
    """Deterministic per-epoch shuffle supporting mid-epoch resume."""

    def __init__(self, n: int, seed: int):
        self.n = n
        self.seed = seed
        self.epoch = 0
        self.start = 0

    def set_epoch(self, epoch: int, start: int = 0) -> None:
        self.epoch = epoch
        self.start = start

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed * 1_000_003 + self.epoch)
        return iter(torch.randperm(self.n, generator=g)[self.start:].tolist())

    def __len__(self) -> int:
        return self.n - self.start


def atomic_save(final: Path, model, opt, sched, scaler, meta: dict) -> None:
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


@torch.no_grad()
def evaluate(model, loader, dev, amp_dtype, stage2: bool, max_batches: int | None = None) -> float:
    raw = model._orig_mod if hasattr(model, "_orig_mod") else model
    raw.eval()
    tot, n = 0.0, 0
    for b, batch in enumerate(loader):
        if max_batches is not None and b >= max_batches:
            break
        ev, ts, bs, we, nbt, bm, phi, t5, t5m, clap, has_text, is_expr = (x.to(dev, non_blocking=True) for x in batch)
        null = ~has_text
        with torch.autocast("cuda", dtype=amp_dtype):
            logits, e_hat, _ = raw(ev, ts, bs, we, phi, t5, t5m, clap, null_mask=null, cond_drop=False,
                                   traj_blend=1.0 if stage2 else 0.0)
            loss, _ = raw.compute_loss(logits, ev[:, 1:], e_hat, we, nbt, bm, has_text, is_expr, stage2=stage2)
        check_finite(loss, "validation")
        tot += loss.item()
        n += 1
    raw.train()
    return tot / max(n, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="lxm1/stage1")
    p.add_argument("--proc", default=str(PROC))
    p.add_argument("--preset", choices=["lite", "base", "pro"], default="base")
    p.add_argument("--text_only", action="store_true")
    p.add_argument("--init_from", default=None)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--micro_batch", type=int, default=16)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--wd", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--max_len", type=int, default=None)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--cond_drop", type=float, default=0.15)
    p.add_argument("--grad_ckpt", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit_train", type=int, default=None)
    p.add_argument("--val_batches", type=int, default=None)
    p.add_argument("--max_steps", type=int, default=None)
    p.add_argument("--eval_every", type=int, default=1000)
    p.add_argument("--eval_batches", type=int, default=50)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--save_every", type=int, default=250)
    p.add_argument("--resume", default=None)
    p.add_argument("--seed", type=int, default=1234)
    a = p.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for training")
    dev = torch.device("cuda")
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    use_bf16 = a.bf16 and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = None if use_bf16 else torch.amp.GradScaler("cuda")

    run_dir = ROOT / "runs" / a.run
    run_dir.mkdir(parents=True, exist_ok=True)
    proc_dir = Path(a.proc)
    info = json.loads((proc_dir / "vocab_info.json").read_text())

    overrides = {"d_t5": int(info["d_t5"]), "dropout": a.dropout, "cond_drop_prob": a.cond_drop}
    if a.max_len is not None:
        overrides["max_seq_len"] = a.max_len
    cfg = ModelConfig.from_preset(a.preset, **overrides)
    model = NicoleModel(cfg).to(dev)
    model.gradient_checkpointing = a.grad_ckpt

    if a.init_from:
        if a.resume:
            raise SystemExit("--init_from starts a new run; use --resume to continue an existing one")
        model.load_state_dict(load_file(str(Path(a.init_from) / "model.safetensors")))
        print(f"[init] weights from {a.init_from}", flush=True)

    if a.compile:
        model = torch.compile(model)

    raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
    (run_dir / "config.json").write_text(json.dumps({"model": cfg.to_dict(), "train": vars(a)}, indent=1))
    print(f"[model] {raw_model.num_params() / 1e6:.2f}M params | preset={a.preset} | amp={amp_dtype}", flush=True)

    train_ds = ParticleDataset("train", cfg.max_seq_len, train=True, limit=a.limit_train,
                               proc_dir=proc_dir, text_only=a.text_only)
    val_ds = ParticleDataset("val", cfg.max_seq_len, train=False, proc_dir=proc_dir, text_only=a.text_only)
    sampler = EpochSampler(len(train_ds), a.seed)
    train_dl = DataLoader(train_ds, batch_size=a.micro_batch, sampler=sampler, drop_last=True,
                          num_workers=a.workers, pin_memory=True, worker_init_fn=seed_worker,
                          persistent_workers=a.workers > 0)
    val_dl = DataLoader(val_ds, batch_size=a.micro_batch, shuffle=False, num_workers=a.workers,
                        pin_memory=True, persistent_workers=a.workers > 0)

    micro_per_epoch = len(train_ds) // a.micro_batch
    steps_per_epoch = max(1, micro_per_epoch // a.accum)
    total_steps = steps_per_epoch * a.epochs
    if a.max_steps:
        total_steps = min(total_steps, a.max_steps)
    print(f"[data] train {len(train_ds)} seqs, val {len(val_ds)} seqs, {steps_per_epoch} steps/ep, total {total_steps}", flush=True)

    opt = make_optimizer(model, a.lr, a.wd)
    sched = make_scheduler(opt, a.warmup, total_steps)
    start_epoch, step, resume_micro = 0, 0, 0
    acc0 = {"ep_loss": 0.0, "ep_steps": 0, "ep_seconds": 0.0}

    if a.resume:
        rd = find_latest(run_dir) if a.resume == "latest" else Path(a.resume)
        if rd is None:
            raise FileNotFoundError(f"no complete checkpoint in {run_dir}")
        st = load_checkpoint(rd, model, opt, sched, scaler)
        step = st["step"]
        if st.get("epoch_complete", True):
            start_epoch = st["epoch"] + 1
        else:
            start_epoch = st["epoch"]
            seen_seqs = st["micro_in_epoch"] * st.get("micro_batch", a.micro_batch)
            resume_micro = seen_seqs // a.micro_batch
            acc0 = st["accumulators"]
        print(f"[resume] {rd}: epoch {start_epoch}, step {step}, micro {resume_micro}", flush=True)

    metrics_f = open(run_dir / "metrics.jsonl", "a", encoding="utf8")
    stage2 = bool(a.text_only)
    done = False

    def snapshot(epoch: int, micro_done: int, acc: dict, complete: bool, extra: dict | None = None) -> dict:
        meta = {
            "epoch": epoch,
            "step": step,
            "epoch_complete": complete,
            "micro_in_epoch": micro_done,
            "micro_batch": a.micro_batch,
            "accum": a.accum,
            "accumulators": acc,
            "model_config": cfg.to_dict(),
            "proc_dir": str(proc_dir),
            "saved_at": time.time(),
        }
        if extra:
            meta.update(extra)
        return meta

    for epoch in range(start_epoch, a.epochs):
        torch.cuda.reset_peak_memory_stats()
        t_ep = time.time()
        first = epoch == start_epoch and resume_micro > 0
        micro0 = resume_micro if first else 0
        acc = dict(acc0) if first else {"ep_loss": 0.0, "ep_steps": 0, "ep_seconds": 0.0}
        committed, committed_micro = dict(acc), micro0
        sampler.set_epoch(epoch, start=micro0 * a.micro_batch)
        win_loss, win_cnt, t_win = 0.0, 0, time.time()
        opt.zero_grad(set_to_none=True)

        try:
            for it, batch in enumerate(train_dl, start=micro0):
                ev, ts, bs, we, nbt, bm, phi, t5, t5m, clap, has_text, is_expr = (x.to(dev, non_blocking=True) for x in batch)
                # Stage 2 smoothly blends from ground-truth wave e_b toward predicted trajectory e_hat.
                traj_blend = min(1.0, step / max(1, total_steps // 2)) if stage2 else 0.0
                null = ~has_text
                with torch.autocast("cuda", dtype=amp_dtype):
                    logits, e_hat, _ = model(ev, ts, bs, we, phi, t5, t5m, clap, null_mask=null, traj_blend=traj_blend)
                    loss, parts = raw_model.compute_loss(
                        logits, ev[:, 1:], e_hat, we, nbt, bm, has_text, is_expr, stage2=stage2
                    )
                check_finite(loss, f"epoch {epoch} iter {it}")
                if scaler is not None:
                    scaler.scale(loss / a.accum).backward()
                else:
                    (loss / a.accum).backward()

                acc["ep_loss"] += loss.item()
                acc["ep_steps"] += 1
                win_loss += loss.item()
                win_cnt += 1
                if (it + 1) % a.accum != 0:
                    continue

                if scaler is not None:
                    scaler.unscale_(opt)
                    gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    sb = scaler.get_scale()
                    scaler.step(opt)
                    scaler.update()
                    if scaler.get_scale() >= sb:
                        sched.step()
                else:
                    gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                opt.zero_grad(set_to_none=True)

                step += 1
                committed_micro = it + 1
                committed = dict(acc)
                committed["ep_seconds"] = acc0["ep_seconds"] * first + (time.time() - t_ep)

                if step % a.log_every == 0:
                    dt = max(time.time() - t_win, 1e-6)
                    print(
                        f"ep {epoch} step {step}/{total_steps} loss {win_loss / max(win_cnt, 1):.4f} "
                        f"pitch {parts['pitch']:.3f} ped {parts['cc64']:.3f} traj {parts['traj']:.3f} "
                        f"gnorm {gnorm.item():.2f} lr {sched.get_last_lr()[0]:.2e} "
                        f"vram {torch.cuda.max_memory_allocated() / 2**30:.2f}GB ({dt:.1f}s)",
                        flush=True,
                    )
                    win_loss, win_cnt, t_win = 0.0, 0, time.time()

                if a.eval_every and step % a.eval_every == 0:
                    vl = evaluate(model, val_dl, dev, amp_dtype, stage2, a.eval_batches)
                    print(f"[val-check] step {step} val_loss {vl:.4f}", flush=True)
                    metrics_f.write(json.dumps({"epoch": epoch, "step": step, "val_check_loss": vl}) + "\n")
                    metrics_f.flush()
                    t_win = time.time()

                if a.save_every and step % a.save_every == 0:
                    atomic_save(run_dir / "ckpt_latest", model, opt, sched, scaler,
                                snapshot(epoch, committed_micro, committed, False))
                    print(f"[ckpt] saved ckpt_latest at step {step}", flush=True)

                if a.max_steps and step >= a.max_steps:
                    done = True
                    break
        except KeyboardInterrupt:
            atomic_save(run_dir / "ckpt_latest", model, opt, sched, scaler,
                        snapshot(epoch, committed_micro, committed, False))
            print(f"[ckpt] interrupted at step {step}; saved ckpt_latest", flush=True)
            metrics_f.close()
            raise SystemExit(130)

        acc = committed
        if committed_micro < steps_per_epoch * a.accum:
            atomic_save(run_dir / "ckpt_latest", model, opt, sched, scaler,
                        snapshot(epoch, committed_micro, committed, False))
            print(f"[ckpt] stopped mid-epoch at step {step}; saved ckpt_latest", flush=True)
            break

        train_loss = acc["ep_loss"] / max(acc["ep_steps"], 1)
        val_loss = evaluate(model, val_dl, dev, amp_dtype, stage2, a.val_batches)
        rec = {
            "epoch": epoch,
            "step": step,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "epoch_seconds": acc["ep_seconds"],
            "lr": sched.get_last_lr()[0],
            "peak_vram_gb": torch.cuda.max_memory_allocated() / 2**30,
        }
        print("[epoch]", json.dumps(rec), flush=True)
        metrics_f.write(json.dumps(rec) + "\n")
        metrics_f.flush()
        atomic_save(run_dir / f"ckpt_ep{epoch:03d}", model, opt, sched, scaler,
                    snapshot(epoch, committed_micro, acc, True, {"metrics": rec}))
        if done:
            break
    metrics_f.close()


if __name__ == "__main__":
    main()
