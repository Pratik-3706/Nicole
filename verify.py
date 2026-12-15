"""Mandatory verification suite. Every audit uses the real model class, real preprocessed
captioned MIDI data and real CLAP embeddings. Results (pass/fail + measured numbers) are printed and
written to runs/verify_report.json. Any failed assertion makes the script exit non-zero.

  1. gradient flow      non-zero finite grads on CLAP MLP, null embedding, metadata token
                        embeddings, attention weights, LM head after one backward pass
  2. causal masking     changing token t+1 leaves logits at positions <= t unchanged
  3. conditioning       two different prompts -> measurably different next-token distributions
  4. overfit sanity     16 real sequences, 200 steps: loss falls steeply, never NaN/Inf
  5. VRAM               peak allocated < 3.3 GB at seq_len=1024 with the real micro-batch,
                        accumulation, FP16 AMP and gradient checkpointing (full optimizer steps)
  6. end-to-end         transition prompt -> valid non-empty .mid and .wav, with stats

Usage: python verify.py --ckpt runs/v1/ckpt_ep009   (ckpt needed for audits 3-trained and 6)
"""
from __future__ import annotations

import argparse
import json
import math
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from common import PROC as DEFAULT_PROC, ROOT, MetaVocab

PROC = DEFAULT_PROC   # set by --proc (v1: data/processed, piano: data/processed_piano*)
from dataset import TokenDataset
from model import MusicTransformer
from train import lm_loss, make_optimizer, make_scheduler, model_config_from_data

DEV = torch.device("cuda")
RESULTS: dict = {}


def record(name, ok: bool, **info):
    RESULTS[name] = {"pass": bool(ok), **info}
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {json.dumps(info, default=str)}", flush=True)


def real_batch(n: int, max_len: int = 1024, split: str = "train", min_len: int | None = None):
    """First n real sequences of a split (deterministic start windows), optionally only those
    with at least min_len tokens (so VRAM is measured on full-length windows)."""
    ds = TokenDataset(split, max_len, train=False, mode="piece", proc_dir=PROC)  # item i = start window of piece i
    idx = [i for i in range(len(ds.index)) if min_len is None or ds.index[i][1] >= min_len][:n]
    if len(idx) < n:
        raise RuntimeError(f"only {len(idx)} sequences in {split} with >= {min_len} tokens")
    items = [ds[i] for i in idx]
    inp, tgt, clap, _has_text = (torch.stack(x) for x in zip(*items))
    return inp.to(DEV), tgt.to(DEV), clap.to(DEV)


def fresh_model(**over):
    cfg = model_config_from_data(PROC, **over)
    torch.manual_seed(0)
    return MusicTransformer(cfg).to(DEV), cfg


# --------------------------------------------------------------------------- 1
def audit_gradients():
    model, cfg = fresh_model()
    model.train()
    model.gradient_checkpointing = True
    inp, tgt, clap = real_batch(4)
    with torch.autocast("cuda", dtype=torch.float16):
        logits = model(inp, clap, cond_drop=False)
    loss = lm_loss(logits, tgt, cfg.pad_id)
    loss.backward()
    # the null embedding only receives gradient through dropped rows -> second pass with all rows dropped
    with torch.autocast("cuda", dtype=torch.float16):
        pre = model.prefix(clap, torch.ones(len(clap), dtype=torch.bool, device=DEV))
        x = torch.cat([pre.to(model.tok_emb.weight.dtype), model.tok_emb(inp)], 1)
        for b in model.blocks:
            x = b(x, model.rope)
        l2 = lm_loss(model.lm_head(model.norm_f(x[:, cfg.n_prefix:])), tgt, cfg.pad_id)
    l2.backward()

    mv = MetaVocab.load(PROC / "meta_vocab.json")
    used_meta = sorted({int(t) for t in inp.flatten().tolist() if t >= mv.offset})
    g = model.tok_emb.weight.grad
    checks = {
        "cond_proj.fc1.weight": model.cond_proj.fc1.weight.grad,
        "cond_proj.fc2.weight": model.cond_proj.fc2.weight.grad,
        "null_emb": model.null_emb.grad,
        "metadata_token_embeddings(rows used in batch)": g[used_meta],
        "blocks.0.attn.qkv.weight": model.blocks[0].attn.qkv.weight.grad,
        f"blocks.{cfg.n_layers-1}.attn.proj.weight": model.blocks[-1].attn.proj.weight.grad,
        "lm_head.weight": model.lm_head.weight.grad,
    }
    info, ok = {}, True
    for k, gr in checks.items():
        if gr is None:
            info[k] = "NO GRAD"
            ok = False
            continue
        n = gr.float().norm().item()
        fin = bool(torch.isfinite(gr).all())
        rows_nonzero = None
        if k.startswith("metadata"):
            rows_nonzero = int((gr.float().abs().sum(1) > 0).sum())
            ok &= rows_nonzero == len(used_meta)
        info[k] = {"grad_norm": n, "finite": fin, **({"rows_nonzero": f"{rows_nonzero}/{len(used_meta)}"}
                                                    if rows_nonzero is not None else {})}
        ok &= fin and n > 0
    # also: no parameter that should train is frozen/detached
    frozen = [n for n, p in model.named_parameters() if not p.requires_grad]
    ok &= not frozen
    record("1_gradient_flow", ok, loss=loss.item(), frozen_params=frozen, grads=info)


# --------------------------------------------------------------------------- 2
@torch.no_grad()
def audit_causal():
    model, cfg = fresh_model()
    model.eval()
    inp, _, clap = real_batch(2, min_len=1025)
    worst, ok = 0.0, True
    for t in (0, 10, 100, 511, 1000):
        a = inp.clone()
        b = inp.clone()
        b[:, t + 1] = (b[:, t + 1] + 7) % cfg.vocab_size
        la = model(a, clap, cond_drop=False).float()   # fp32 for an exact comparison
        lb = model(b, clap, cond_drop=False).float()
        before = (la[:, :t + 1] - lb[:, :t + 1]).abs().max().item()
        after = (la[:, t + 1:] - lb[:, t + 1:]).abs().max().item()
        worst = max(worst, before)
        ok &= before == 0.0 and after > 0.0
        print(f"   t={t}: max|dlogits| at <=t = {before:.3e}, at >t = {after:.3e}")
    record("2_causal_masking", ok, max_abs_change_before_t=worst, dtype="float32")


# --------------------------------------------------------------------------- 3
@torch.no_grad()
def audit_conditioning(ckpt: str | None):
    from generate import clap_encode, load_model
    prompts = ["A sad, slow and melancholic solo piano ballad in a minor key.",
               "An energetic, fast and happy electronic dance track with drums and synth bass."]
    e = clap_encode(prompts).to(DEV)
    cos = float((e[0] * e[1]).sum())
    out = {"clap_cosine_between_prompts": cos}
    ok = True
    models = [("random_init", fresh_model()[0])]
    if ckpt:
        models.append(("trained:" + ckpt, load_model(Path(ckpt), DEV)[0]))
    info = json.loads((PROC / "vocab_info.json").read_text())
    for name, m in models:
        m.eval()
        x = torch.tensor([[info["bos_id"]]] * 2, device=DEV)
        logits = m(x, e, cond_drop=False).float()[:, -1]
        lp = torch.log_softmax(logits, -1)
        p = lp.exp()
        kl = float((p[0] * (lp[0] - lp[1])).sum())
        tv = float(0.5 * (p[0] - p[1]).abs().sum())
        res = {"kl_p0_p1_first_token": kl, "total_variation": tv}
        if name.startswith("trained"):
            # deeper check on a real piece: identical tokens, different text -> different predictions
            inp, _, _ = real_batch(1, split="val")
            inp2 = inp.repeat(2, 1)
            l2 = torch.log_softmax(m(inp2, e, cond_drop=False).float(), -1)
            pad = info["pad_id"]
            valid = inp[0] != pad
            kl_tok = (l2[0].exp() * (l2[0] - l2[1])).sum(-1)[valid]
            res["mean_kl_over_real_sequence"] = float(kl_tok.mean())
            mv = MetaVocab.load(PROC / "meta_vocab.json")
            top_key = [mv.id_to_name.get(int(i), str(int(i))) for i in torch.topk(lp[0], 3).indices], \
                      [mv.id_to_name.get(int(i), str(int(i))) for i in torch.topk(lp[1], 3).indices]
            res["top3_first_token_prompt0"], res["top3_first_token_prompt1"] = top_key
            ok &= res["mean_kl_over_real_sequence"] > 1e-3
        ok &= kl > 1e-4
        out[name] = res
    record("3_conditioning_sensitivity", ok, **out)


# --------------------------------------------------------------------------- 4
def audit_overfit(steps: int = 200):
    model, cfg = fresh_model(dropout=0.0, cond_drop_prob=0.0)
    model.train()
    model.gradient_checkpointing = True
    inp, tgt, clap = real_batch(16)
    opt = make_optimizer(model, 1e-3, 0.0)
    sched = make_scheduler(opt, 20, steps, min_ratio=0.1)
    scaler = torch.amp.GradScaler("cuda")
    losses = []
    t0 = time.time()
    for s in range(steps):
        tot = 0.0
        for mb in range(2):  # 2 micro-batches of 8 = the 16 sequences
            sl = slice(mb * 8, (mb + 1) * 8)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(inp[sl], clap[sl])
            loss = lm_loss(logits, tgt[sl], cfg.pad_id)
            if not torch.isfinite(loss):
                record("4_overfit_sanity", False, error=f"non-finite loss at step {s}", losses=losses)
                return
            scaler.scale(loss / 2).backward()
            tot += loss.item() / 2
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        opt.zero_grad(set_to_none=True)
        losses.append(tot)
        if s % 25 == 0 or s == steps - 1:
            print(f"   step {s}: loss {tot:.4f}")
    first, last = losses[0], losses[-1]
    ok = all(math.isfinite(l) for l in losses) and last < 0.25 * first and last < 1.0
    record("4_overfit_sanity", ok, steps=steps, sequences=16, initial_loss=first, final_loss=last,
           ln_vocab=math.log(cfg.vocab_size), seconds=round(time.time() - t0, 1),
           curve=[round(l, 4) for l in losses[::20]] + [round(last, 4)])
    (ROOT / "runs").mkdir(exist_ok=True)
    (ROOT / "runs" / "overfit_curve.json").write_text(json.dumps(losses))


# --------------------------------------------------------------------------- 5
def audit_vram(micro_batch: int, accum: int, steps: int = 3):
    torch.cuda.empty_cache()
    model, cfg = fresh_model()
    model.train()
    model.gradient_checkpointing = True
    inp, tgt, clap = real_batch(micro_batch * accum, min_len=1025)
    full = int((tgt != cfg.pad_id).sum(1).min())
    opt = make_optimizer(model, 6e-4, 0.1)
    scaler = torch.amp.GradScaler("cuda")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(steps):
        for mb in range(accum):
            sl = slice(mb * micro_batch, (mb + 1) * micro_batch)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = lm_loss(model(inp[sl], clap[sl]), tgt[sl], cfg.pad_id)
            scaler.scale(loss / accum).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update()
        opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() / 2**30
    reserved = torch.cuda.max_memory_reserved() / 2**30
    free, total = torch.cuda.mem_get_info()
    ok = peak < 3.3
    record("5_vram", ok, peak_allocated_gb=round(peak, 3), peak_reserved_gb=round(reserved, 3),
           limit_gb=3.3, seq_len=inp.shape[1], prefix_tokens=cfg.n_prefix, micro_batch=micro_batch,
           accum=accum, min_real_target_tokens_per_seq=full, fp16_amp=True, grad_checkpointing=True,
           params_m=round(model.num_params() / 1e6, 2), gpu_total_gb=round(total / 2**30, 2))
    del model, opt
    torch.cuda.empty_cache()


# --------------------------------------------------------------------------- 6
def audit_end_to_end(ckpt: str, text: str):
    from generate import build_argparser, run
    out = ROOT / "outputs" / "verify_transition"
    args = build_argparser().parse_args(["--ckpt", ckpt, "--text", text, "--out", str(out), "--seed", "7"])
    rep = run(args)
    mid, wav = Path(rep["midi_path"]), Path(rep["wav_path"])
    vocab = json.loads((PROC / "vocab_info.json").read_text())
    ok = (mid.exists() and mid.stat().st_size > 0 and wav.exists() and wav.stat().st_size > 0
          and rep["midi_notes"] > 0 and rep["wav_duration_s"] > 1.0 and rep["wav_rms"] > 1e-4
          and rep["token_error_ratio"] < 0.05 and len(rep["phases"]) >= 2
          and rep["midi_bars_detected"] == args.bars_per_phase * len(rep["phases"]))
    record("6_end_to_end", ok, prompts=rep["prompts"], midi=str(mid), wav=str(wav),
           midi_duration_s=round(rep["midi_duration_s"], 2), wav_duration_s=round(rep["wav_duration_s"], 2),
           note_count=rep["midi_notes"], tracks=rep["midi_tracks"], bars=rep["midi_bars_detected"],
           token_error_ratio=rep["token_error_ratio"], total_tokens=rep["total_tokens"],
           vocab_midi=vocab["vocab_midi"], tempo_events_inserted=rep["tempo_events_inserted"],
           phases=[{"prompt": p["prompt"], "meta": p["metadata"], "bars": p["bars"]} for p in rep["phases"]])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=None)
    p.add_argument("--proc", default=str(DEFAULT_PROC), help="preprocessed data folder to audit with")
    p.add_argument("--only", nargs="*", default=None, help="subset of audits, e.g. 1 2 5")
    p.add_argument("--micro_batch", type=int, default=8)
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--overfit_steps", type=int, default=200)
    p.add_argument("--text", default="sad piano beats which goes anxious")
    a = p.parse_args()
    global PROC
    PROC = Path(a.proc)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    run_all = a.only is None
    todo = [
        ("1", audit_gradients, ()), ("2", audit_causal, ()), ("3", audit_conditioning, (a.ckpt,)),
        ("4", audit_overfit, (a.overfit_steps,)), ("5", audit_vram, (a.micro_batch, a.accum)),
        ("6", audit_end_to_end, (a.ckpt, a.text)),
    ]
    for key, fn, args in todo:
        if not run_all and key not in a.only:
            continue
        if key == "6" and not a.ckpt:
            record("6_end_to_end", False, error="--ckpt is required for the end-to-end audit")
            continue
        try:
            fn(*args)
        except Exception as e:  # surfaced, never swallowed: recorded as FAIL with traceback
            traceback.print_exc()
            record(fn.__name__, False, error=f"{type(e).__name__}: {e}")
        torch.cuda.empty_cache()
    rp = ROOT / "runs" / "verify_report.json"
    rp.parent.mkdir(exist_ok=True)
    prev = json.loads(rp.read_text()) if rp.exists() and not run_all else {}
    prev.update(RESULTS)
    rp.write_text(json.dumps(prev, indent=1, default=str))
    failed = [k for k, v in RESULTS.items() if not v["pass"]]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} audits passed" + (f"; FAILED: {failed}" if failed else ""))
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
