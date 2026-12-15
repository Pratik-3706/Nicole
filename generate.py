"""Inference: text prompt(s) -> MIDI -> WAV.

  * Classifier-free guidance: every step runs a conditional row (CLAP prefix) and an
    unconditional row (learned null embedding) and mixes logits u + g * (c - u).
  * temperature, top-k, top-p sampling.
  * Grammar-constrained metadata block (KEY, TEMPO, 1-4 INST, META_END): each slot is either
    supplied by the user (--key/--bpm/--instruments) or sampled from the model under the
    text conditioning. During the music part, metadata/PAD/BOS/EOS tokens are masked, and
    (by default) Program tokens are restricted to the instruments in the metadata block.
  * Mood transitions: phase 1 generates bars 1..N under prompt 1; the last C bars are kept as
    autoregressive context, the CLAP prefix is swapped to prompt 2 (key/instruments locked,
    tempo bin re-sampled under prompt 2 unless given) and bars N+1..2N are generated.
    Any number of phases is supported.
  * Decode with the saved MidiTok tokenizer, render with FluidSynth + FluidR3_GM.sf2.

Examples:
  python generate.py --ckpt runs/v1/ckpt_ep009 --text "sad piano beats which goes anxious"
  python generate.py --ckpt runs/v1/ckpt_ep009 --prompt "sad slow piano beat" --prompt "anxious tense fast piano beat"
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from common import (PROC, ROOT, TIME_SIGNATURES, MetaVocab, clap_text_features, load_tokenizer,
                    normalise_key, tempo_bin_center)
from model import ModelConfig, MusicTransformer

TOOLS = ROOT / "tools"
# Rendering soundfonts (both full General MIDI banks, both MIT-licensed):
#   musescore: MuseScore_General_Full.sf2 - lossless HQ build; grand piano = public-domain
#              "Splendid Grand" multisamples, CC0 strings/percussion; best piano quality (default)
#   fluidr3:   FluidR3_GM.sf2 - classic GM bank
SOUNDFONTS = {"musescore": TOOLS / "soundfonts" / "MuseScore_General_Full.sf2",
              "fluidr3": TOOLS / "soundfonts" / "FluidR3_GM.sf2"}

# ------------------------------------------------------------------ prompt handling
_TRANSITION = re.compile(r"\s*(?:,|;)?\s*\b(?:which|that|and)?\s*(?:then\s+)?(?:goes|turns|turning|becomes|becoming|"
                         r"transitions?|transitioning|shifts?|shifting|moves?|moving|evolves?|evolving|"
                         r"changes?|changing|builds?|building)\b(?:\s+(?:into|to|towards?))?\s*|\s*->\s*|"
                         r"\s+\bthen\b\s+", re.I)
_SOUND_WORDS = {"piano", "keys", "guitar", "bass", "drums", "drum", "beat", "beats", "strings", "string", "violin",
                "cello", "synth", "pad", "organ", "flute", "choir", "brass", "trumpet", "sax", "saxophone",
                "orchestra", "orchestral", "melody", "track", "song", "music", "ballad", "loop", "harp", "bells"}


def split_transition_text(text: str) -> list[str]:
    """'sad piano beats which goes anxious' -> ['sad piano beats', 'anxious piano beats'].

    Text pre-processing only (no music is generated here): split on transition phrases; a later
    fragment that names no instrument/sound inherits the sound words of the first fragment."""
    parts = [p.strip(" ,.;") for p in _TRANSITION.split(text) if p and p.strip(" ,.;")]
    if len(parts) <= 1:
        return [text.strip()]
    first_words = parts[0].split()
    idx = next((i for i, w in enumerate(first_words) if w.lower().strip(",.") in _SOUND_WORDS), None)
    tail = " ".join(first_words[idx:]) if idx is not None else ""
    out = [parts[0]]
    for frag in parts[1:]:
        has_sound = any(w.lower().strip(",.") in _SOUND_WORDS for w in frag.split())
        out.append(frag if has_sound or not tail else f"{frag} {tail}")
    return out


def clap_encode(prompts: list[str], model_name: str = "laion/clap-htsat-unfused") -> torch.Tensor:
    """Frozen CLAP text encoder (FP16, CUDA). Returns L2-normalised (N, 512) float32 on CPU.
    The CLAP model is deleted and the CUDA cache emptied before returning."""
    from transformers import ClapModel, ClapProcessor
    dev = torch.device("cuda")
    model = ClapModel.from_pretrained(model_name, torch_dtype=torch.float16).to(dev).eval()
    proc = ClapProcessor.from_pretrained(model_name)
    with torch.inference_mode():
        inp = proc(text=prompts, return_tensors="pt", padding=True, truncation=True)
        e = clap_text_features(model, {k: v.to(dev) for k, v in inp.items()}).cpu()
    del model, proc
    torch.cuda.empty_cache()
    if not torch.isfinite(e).all():
        raise RuntimeError("non-finite CLAP embedding")
    return e


# ------------------------------------------------------------------ model loading
def load_model(ckpt: Path, dev):
    from safetensors.torch import load_file
    state = json.loads((ckpt / "state.json").read_text())
    cfg = ModelConfig(**state["model_config"])
    model = MusicTransformer(cfg)
    model.load_state_dict(load_file(str(ckpt / "model.safetensors")))
    return model.to(dev).eval(), cfg, state


# ------------------------------------------------------------------ sampler
class Sampler:
    def __init__(self, model: MusicTransformer, cfg: ModelConfig, tok, mv: MetaVocab, info: dict, a, dev):
        self.m, self.cfg, self.tok, self.mv, self.info, self.a, self.dev = model, cfg, tok, mv, info, a, dev
        V = cfg.vocab_size
        self.V = V
        self.vocab_midi = info["vocab_midi"]
        self.bar_id = info["bar_id"]
        self.piano = info.get("profile") == "piano"
        # expansion of every MIDI-vocab id into base REMI tokens (identity without BPE)
        proc = Path(a.proc_resolved)
        if (proc / "bpe_expansion.json").exists():
            self.expansion = json.loads((proc / "bpe_expansion.json").read_text())
        else:
            self.expansion = [[tok[i]] for i in range(self.vocab_midi)]
        self.bar_ids = {i for i, v in enumerate(self.expansion) if v and v[0] == "Bar_None"}
        self.key_ids = [i for i in mv.ids_of_prefix("KEY_") if i != mv.name_to_id["KEY_UNK"]]
        self.tempo_ids = mv.ids_of_prefix("TEMPO_")
        self.ts_ids = mv.ids_of_prefix("TS_")
        self.inst_ids = mv.ids_of_prefix("INST_")
        self.music_mask = torch.zeros(V, dtype=torch.bool, device=dev)
        self.music_mask[:self.vocab_midi] = True
        for t in [info["pad_id"], info["bos_id"], info["eos_id"]] + list(info.get("empty_ids", [])):
            self.music_mask[t] = False
        self.bar_mask = torch.zeros(V, dtype=torch.bool, device=dev)
        self.bar_mask[sorted(self.bar_ids)] = True
        self.program_tok = {}
        for name, i in tok.vocab.items():
            if name.startswith("Program_"):
                self.program_tok[int(name.split("_")[1])] = i
        self.tempo_tok_ids = {i for i, v in enumerate(self.expansion) if any(t.startswith("Tempo_") for t in v)}
        self.gen = torch.Generator(device=dev)
        self.gen.manual_seed(a.seed)
        self.max_ctx = cfg.max_seq_len  # discrete tokens the model was trained on

    # -- one CFG forward
    def _mix(self, lc, lu):
        g = self.a.guidance_scale
        return lc.float() if g == 1.0 else (lu.float() + g * (lc.float() - lu.float()))

    def start(self, tokens: list[int], clap: torch.Tensor):
        t = torch.tensor([tokens, tokens], device=self.dev)
        c = torch.stack([clap.to(self.dev), self.m.null_emb.detach().float()])
        with torch.autocast("cuda", dtype=torch.float16):
            logits, cache = self.m.start_cache(t, c)
        self.cache = cache
        self.n_tokens = len(tokens)
        return self._mix(logits[0], logits[1])

    def step(self, token: int):
        with torch.autocast("cuda", dtype=torch.float16):
            logits = self.m.step_cache(torch.tensor([token, token], device=self.dev), self.cache)
        self.n_tokens += 1
        return self._mix(logits[0], logits[1])

    def sample(self, logits: torch.Tensor, allowed: torch.Tensor | list[int]) -> int:
        a = self.a
        mask = torch.zeros(self.V, dtype=torch.bool, device=self.dev)
        if isinstance(allowed, torch.Tensor):
            mask |= allowed
        else:
            mask[allowed] = True
        logits = logits.masked_fill(~mask, float("-inf")) / max(a.temperature, 1e-5)
        if a.top_k > 0:
            k = min(a.top_k, int(mask.sum()))
            kth = torch.topk(logits, k).values[-1]
            logits = logits.masked_fill(logits < kth, float("-inf"))
        probs = torch.softmax(logits, -1)
        if a.top_p < 1.0:
            sp, si = torch.sort(probs, descending=True)
            cum = sp.cumsum(-1)
            drop = cum - sp > a.top_p
            sp = sp.masked_fill(drop, 0.0)
            probs = torch.zeros_like(probs).scatter_(0, si, sp)
            probs = probs / probs.sum()
        if not torch.isfinite(probs).all() or probs.sum() <= 0:
            raise RuntimeError("sampling distribution is degenerate (no allowed token has finite probability)")
        return int(torch.multinomial(probs, 1, generator=self.gen))

    # -- metadata block (grammar constrained); returns tokens after BOS and logits after them
    def metadata(self, clap, key=None, ts=None, bpm=None, instruments=None):
        seq = [self.info["bos_id"]]
        logits = self.start(seq, clap)
        forced_key = self.mv.key_id(key) if key else None
        tok = forced_key if forced_key is not None else self.sample(logits, self.key_ids)
        seq.append(tok); logits = self.step(tok)
        tok = self.mv.ts_id(ts) if ts else self.sample(logits, self.ts_ids)
        seq.append(tok); logits = self.step(tok)
        tok = self.mv.tempo_id(bpm) if bpm else self.sample(logits, self.tempo_ids)
        seq.append(tok); logits = self.step(tok)
        if not self.mv.instruments:
            pass                                   # piano profile: no instrument slots
        elif instruments:
            for p in instruments[:4]:
                tok = self.mv.inst_id(p)
                seq.append(tok); logits = self.step(tok)
        else:
            chosen = []
            while len(chosen) < 4:
                allowed = [i for i in self.inst_ids if i not in chosen]
                if chosen:
                    allowed = allowed + [self.mv.meta_end]
                tok = self.sample(logits, allowed)
                if tok == self.mv.meta_end:
                    break
                chosen.append(tok)
                seq.append(tok); logits = self.step(tok)
        seq.append(self.mv.meta_end)
        logits = self.step(self.mv.meta_end)
        return seq, logits

    def decode_meta(self, meta_seq):
        names = [self.mv.id_to_name[t] for t in meta_seq[1:]]
        key = next(n for n in names if n.startswith("KEY_"))[4:].replace("_", " ")
        ts = next(n for n in names if n.startswith("TS_"))[3:]
        tb = int(next(n for n in names if n.startswith("TEMPO_")).split("_")[1])
        inst = [int(n.split("_")[1]) for n in names if n.startswith("INST_")] if self.mv.instruments else [0]
        return {"key": key, "time_signature": ts, "tempo_bin": tb, "tempo_bpm_center": tempo_bin_center(tb),
                "instruments": inst}

    def music_allowed(self, programs: list[int]):
        allowed = self.music_mask.clone()
        if self.piano:
            return allowed                          # no Program tokens exist: only piano can be produced
        if self.a.constrain_programs:
            keep = {(-1 if p == 128 else p) for p in programs}
            for prog, tid in self.program_tok.items():
                if prog not in keep:
                    allowed[tid] = False
        return allowed

    def generate_bars(self, head: list[int], ctx: list[int], logits, clap, n_bars: int, allowed):
        """Continue after `head + ctx` (already in the cache) until n_bars NEW bars are complete.
        Returns the new tokens (not including ctx)."""
        # Phase 1 (no ctx): the first token is forced to Bar, so new Bar #1 opens bar 1.
        # Later phases: ctx ends inside the last bar; tokens before the first new Bar finish that
        # bar, and new Bar #1 opens the first bar of this phase. Either way, sampling Bar number
        # n_bars+1 means n_bars bars are complete -> stop without appending it.
        new, bars_started = [], 0
        budget = self.a.max_tokens_per_bar * n_bars
        bar_only = self.bar_mask & allowed
        while True:
            tok = self.sample(logits, bar_only if (not ctx and not new) else allowed)
            if tok in self.bar_ids:
                bars_started += 1
                if bars_started == n_bars + 1:
                    break
            new.append(tok)
            if len(new) > budget:
                raise RuntimeError(f"model produced {len(new)} tokens without completing {n_bars} bars "
                                   f"(bars started: {bars_started}); try more training or other sampling settings")
            # keep within the trained context window: re-prime with head + the most recent bars
            if self.n_tokens >= self.max_ctx:
                recent = ctx + new
                bars = [i for i, t in enumerate(recent) if t in self.bar_ids]
                cut = next((b for b in bars if len(recent) - b <= self.max_ctx // 2), bars[-1] if bars else 0)
                logits = self.start(head + recent[cut:], clap)
            else:
                logits = self.step(tok)
        return new


def bars_of(tokens: list[int], bar_ids: set[int]) -> list[int]:
    return [i for i, t in enumerate(tokens) if t in bar_ids]


def bar_start_tick(score, bar_index: int) -> int:
    """Tick at which bar `bar_index` (0-based) starts, honouring the score's time signatures."""
    tpq = score.ticks_per_quarter
    sigs = sorted(((t.time, t.numerator, t.denominator) for t in score.time_signatures), key=lambda x: x[0])
    num, den = (sigs[0][1], sigs[0][2]) if sigs else (4, 4)
    tick, k = 0, 0
    for b in range(bar_index):
        while k < len(sigs) and sigs[k][0] <= tick:
            num, den = sigs[k][1], sigs[k][2]
            k += 1
        tick += int(num * tpq * 4 / den)
    return tick


def render_wav(mid: Path, wav: Path, sf2: Path, sample_rate: int = 44100) -> None:
    exe = shutil.which("fluidsynth") or str(TOOLS / "fluidsynth" / "bin" / "fluidsynth.exe")
    if not Path(exe).exists() and shutil.which(exe) is None:
        raise FileNotFoundError(f"FluidSynth executable not found (looked on PATH and at {exe})")
    if not sf2.exists():
        raise FileNotFoundError(f"SoundFont not found: {sf2}")
    cmd = [exe, "-ni", "-q", "-g", "0.7", "-r", str(sample_rate), "-F", str(wav), str(sf2), str(mid)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not wav.exists() or wav.stat().st_size < 1000:
        raise RuntimeError(f"FluidSynth failed (rc={r.returncode}): {r.stderr[-2000:]}")
    trim_tail(wav)


def trim_tail(wav: Path, threshold: float = 1e-3, keep_s: float = 0.75) -> None:
    """FluidSynth renders until every voice has fully decayed (long piano releases can add
    20+ s of near-silence). Cut audio below ~-60 dBFS at the end, keeping a short natural tail."""
    import soundfile as sf
    audio, sr = sf.read(str(wav), always_2d=True)
    loud = np.flatnonzero(np.abs(audio).max(axis=1) > threshold)
    if len(loud) == 0:
        raise RuntimeError(f"rendered audio is silent: {wav}")
    end = min(len(audio), int(loud[-1] + keep_s * sr))
    if end < len(audio):
        sf.write(str(wav), audio[:end], sr, subtype="PCM_16")


def run(a) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available")
    dev = torch.device("cuda")
    if a.prompt:
        prompts = a.prompt
    elif a.text:
        prompts = split_transition_text(a.text)
    else:
        raise ValueError("give --text or one/more --prompt")
    print(f"[phases] {prompts}", flush=True)

    # 1) CLAP (loaded, used, unloaded before the music model is loaded)
    claps = clap_encode(prompts, a.clap_model)

    # 2) music model + exact tokenizer/vocab used in preprocessing (folder recorded in the checkpoint)
    ck_state = json.loads((Path(a.ckpt) / "state.json").read_text())
    proc = Path(a.proc or ck_state.get("proc_dir") or PROC)
    a.proc_resolved = str(proc)
    tok = load_tokenizer(proc / "tokenizer.json")
    mv = MetaVocab.load(proc / "meta_vocab.json")
    info = json.loads((proc / "vocab_info.json").read_text())
    model, cfg, _ = load_model(Path(a.ckpt), dev)
    if cfg.vocab_size != info["vocab_size"]:
        raise RuntimeError("checkpoint vocab size does not match preprocessed vocab")
    S = Sampler(model, cfg, tok, mv, info, a, dev)

    bpms = a.bpm or []
    music: list[int] = []
    phases_report = []
    locked_key, locked_inst = (normalise_key(a.key) if a.key else None), a.instruments
    locked_ts = a.time_signature
    t0 = time.time()
    for pi, (prompt, clap) in enumerate(zip(prompts, claps)):
        bpm = bpms[pi] if pi < len(bpms) else (bpms[-1] if bpms and a.lock_tempo else None)
        meta_seq, logits = S.metadata(clap, key=locked_key, ts=locked_ts, bpm=bpm, instruments=locked_inst)
        meta = S.decode_meta(meta_seq)
        if pi == 0:
            locked_key = locked_key or meta["key"]
            locked_ts = locked_ts or meta["time_signature"]
            locked_inst = locked_inst or meta["instruments"]
            ctx = []
        else:
            starts = bars_of(music, S.bar_ids)
            keep_from = starts[-a.context_bars] if len(starts) >= a.context_bars else 0
            ctx = music[keep_from:]
            # feed the retained bars under the NEW conditioning prefix
            logits = S.start(meta_seq + ctx, clap)
        allowed = S.music_allowed(meta["instruments"])
        new = S.generate_bars(meta_seq, ctx, logits, clap, a.bars_per_phase, allowed)
        start_bar = len(bars_of(music, S.bar_ids)) + 1
        music += new
        phases_report.append({"prompt": prompt, "metadata": meta, "context_tokens": len(ctx),
                              "new_tokens": len(new), "bars": [start_bar, start_bar + a.bars_per_phase - 1],
                              "emitted_tempo_token": any(t in S.tempo_tok_ids for t in new)})
        print(f"[phase {pi+1}] '{prompt}' meta={meta} ctx={len(ctx)} new={len(new)} tokens", flush=True)
    gen_s = time.time() - t0

    # 3) decode -> MIDI
    from miditok import TokSequence
    from symusic import Tempo
    if S.piano:
        seq = TokSequence(tokens=[t for i in music for t in S.expansion[i]])   # BPE ids -> base REMI tokens
    else:
        seq = TokSequence(ids=music)
    tok.complete_sequence(seq)
    err = float(tok.tokens_errors(seq))
    score = tok.decode(seq if tok.one_token_stream else [seq])
    if S.piano:
        bad = [(int(t.program), bool(t.is_drum)) for t in score.tracks if int(t.program) != 0 or t.is_drum]
        if bad or len(score.tracks) != 1:
            raise RuntimeError(f"piano profile produced non-piano output: tracks {bad or len(score.tracks)}")
    inserted = []
    for pi, ph in enumerate(phases_report):
        if not ph["emitted_tempo_token"]:
            tick = bar_start_tick(score, ph["bars"][0] - 1)
            qpm = ph["metadata"]["tempo_bpm_center"]
            score.tempos.append(Tempo(tick, qpm))
            inserted.append({"phase": pi + 1, "tick": tick, "qpm": qpm})
    if inserted:
        score.tempos.sort(key=lambda t: t.time)
        print(f"[tempo] phases without a model-emitted Tempo token got a tempo event from their "
              f"TEMPO metadata bin: {inserted}", flush=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    mid, wav = out.with_suffix(".mid"), out.with_suffix(".wav")
    score.dump_midi(str(mid))

    # 4) render
    sf2 = Path(a.sf2) if a.sf2 else SOUNDFONTS[a.soundfont]
    render_wav(mid, wav, sf2)
    import soundfile as sf
    audio, sr = sf.read(str(wav))
    from symusic import Score
    back = Score(str(mid))
    rep = {"prompts": prompts, "ckpt": str(a.ckpt), "guidance_scale": a.guidance_scale,
           "temperature": a.temperature, "top_p": a.top_p, "top_k": a.top_k, "seed": a.seed,
           "phases": phases_report, "total_tokens": len(music), "generation_seconds": round(gen_s, 2),
           "token_error_ratio": err, "tempo_events_inserted": inserted,
           "midi_path": str(mid), "wav_path": str(wav), "soundfont": str(sf2),
           "wav_peak": float(np.max(np.abs(audio))) if len(audio) else 0.0,
           "midi_notes": int(sum(len(t.notes) for t in back.tracks)),
           "midi_tracks": [{"program": int(t.program), "is_drum": bool(t.is_drum), "notes": len(t.notes)}
                           for t in back.tracks],
           "midi_duration_s": float(back.to("second").end()),
           "midi_bars_detected": len(bars_of(music, S.bar_ids)),
           "profile": "piano" if S.piano else "v1",
           "sustain_intervals": len(back.tracks[0].pedals) if back.tracks else 0,
           "wav_duration_s": len(audio) / sr, "wav_sample_rate": sr,
           "wav_rms": float(np.sqrt(np.mean(np.square(audio)))) if len(audio) else 0.0,
           "wav_bytes": wav.stat().st_size, "midi_bytes": mid.stat().st_size}
    out.with_suffix(".json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "phases"}, indent=1), flush=True)
    return rep


def build_argparser():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--text", help="natural-language prompt; transitions like 'which goes anxious' are split into phases")
    p.add_argument("--prompt", action="append", help="explicit phase prompt (repeat for multiple phases)")
    p.add_argument("--out", default=str(ROOT / "outputs" / "sample"))
    p.add_argument("--proc", default=None, help="preprocessed data folder; default: the one recorded in the checkpoint")
    p.add_argument("--soundfont", choices=sorted(SOUNDFONTS), default="musescore",
                   help="bundled soundfont used for rendering (ignored if --sf2 is given)")
    p.add_argument("--sf2", default=None, help="path to any other .sf2 file")
    p.add_argument("--clap_model", default="laion/clap-htsat-unfused")
    p.add_argument("--guidance_scale", type=float, default=3.0)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--top_k", type=int, default=0)
    p.add_argument("--bars_per_phase", type=int, default=8)
    p.add_argument("--context_bars", type=int, default=4, help="bars retained as context across a phase change (2-4)")
    p.add_argument("--max_tokens_per_bar", type=int, default=400)
    p.add_argument("--key", default=None, help='e.g. "A minor" (otherwise sampled by the model)')
    p.add_argument("--time_signature", default=None, choices=TIME_SIGNATURES,
                   help="otherwise sampled by the model (locked across phases)")
    p.add_argument("--bpm", type=float, action="append", help="tempo per phase (repeatable); otherwise sampled")
    p.add_argument("--lock_tempo", action="store_true", help="reuse the last given --bpm for later phases")
    p.add_argument("--instruments", type=int, nargs="+", default=None,
                   help="GM program numbers (128 = drums); otherwise sampled by the model")
    p.add_argument("--constrain_programs", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--seed", type=int, default=0)
    return p


if __name__ == "__main__":
    run(build_argparser().parse_args())
