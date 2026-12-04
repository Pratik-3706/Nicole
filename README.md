# Nicole: text → MIDI → audio (experiment)

> **Status: experimental research project.** This is a work-in-progress experiment, not a
> finished product. The model is still training, outputs are rough, and text-to-mood control
> is not reliable yet. Interfaces, defaults and results may change at any time.

A from-scratch decoder-only Transformer that turns a text prompt, including mood transitions
such as `"sad piano beats which goes anxious"`, into a `.mid` file and renders it to `.wav`.
It is built to train on a single 4 GB laptop GPU.

## Pipeline

| Stage | Script | What it does |
|---|---|---|
| 1 | `data_prep.py` | Streams a captioned MIDI corpus (a JSON Lines metadata file plus a `.tar.gz` of MIDI files) in one pass. Filters to clean 1–4-instrument files with a supported time signature, confident tags and sensible length/density. Splits strictly by the corpus' own train/test flag; validation is carved from train only. |
| 2 | `preprocess.py` | MidiTok REMI (programs, chords, tempos, time signatures) → flat `uint16` memmap. Prepends `KEY / TS / TEMPO / INST… / META_END` control tokens. Encodes captions offline with a frozen CLAP text encoder (FP16), then unloads it. |
| 3 | `model.py` | 8-layer, d=512, 8-head decoder: RoPE, RMSNorm, SwiGLU, causal SDPA. CLAP embedding → 2-layer MLP → 8 soft prefix tokens, plus a learned null embedding (10% condition dropout) for classifier-free guidance. ~26M parameters. |
| 4 | `train.py` | AdamW, linear warmup + cosine decay, grad-clip 1.0, FP16 autocast + GradScaler, gradient checkpointing, gradient accumulation. Crash-proof: atomic resumable checkpoints every N steps with exact mid-epoch resume (`--resume latest`). |
| 5 | `generate.py` | CFG + temperature/top-k/top-p sampling with grammar-constrained metadata. Phased mood transitions: bars 1–8 on prompt 1, keep the last bars as context, swap the prompt, bars 9–16. MidiTok decode, then FluidSynth render. |
| 6 | `verify.py` | Audits: gradient flow, causal masking, conditioning sensitivity, overfit sanity, VRAM budget, end-to-end artifact. |

Data, checkpoints, generated audio and third-party binaries are **not** part of this repository
(see `.gitignore`). Put your own metadata file and MIDI archive in `data/raw/`, or pass
`--meta` / `--tar` to `data_prep.py`.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu124
.venv\Scripts\pip install -r requirements.txt
```

To render audio you need FluidSynth (on `PATH`, or at `tools/fluidsynth/bin/`) and a General MIDI
soundfont in `tools/soundfonts/` (see *Rendering* below).

## Run

```powershell
python data_prep.py
python preprocess.py
python verify.py --only 1 2 4 5
python train.py --run v1 --epochs 10 --stop_after_epochs 1 --micro_batch 16 --accum 2 --log_every 10 --save_every 250
python verify.py --ckpt runs/v1/ckpt_ep000 --only 3 6
python generate.py --ckpt runs/v1/ckpt_ep000 --text "sad piano beats which goes anxious" --out outputs/sad_to_anxious
```

If training stops for any reason, re-run the same `train.py` command with `--resume latest`. It
continues from the newest complete checkpoint, with the same data order, LR schedule and
optimizer state.

Measured on an RTX 2050 (4 GB, Windows): peak allocated VRAM is 1.18 GB at micro-batch 16 ×
1024 tokens with gradient checkpointing, at about 14–15k target tokens/s.

## Continue training on Colab

The LR schedule spans `--epochs`. `--stop_after_epochs` only ends a session, so resuming
elsewhere continues the same curve.

1. Copy the code, `data/processed/` and `runs/v1/` to Google Drive.
2. In a GPU runtime, copy `data/processed/` to the local disk for speed (keep `runs/` on Drive),
   then:

```python
!pip -q install miditok==3.1.1 symusic==0.6.0 "transformers>=5" safetensors soundfile
!apt-get -qq install -y fluidsynth
!python train.py --run v1 --epochs 10 --micro_batch 32 --accum 1 --resume latest
```

`--micro_batch 32 --accum 1` keeps the same effective batch. On GPUs with 16 GB or more,
`--no-grad_ckpt` trades memory for speed.

## Rendering

`generate.py --soundfont musescore` (default) expects `tools/soundfonts/MuseScore_General_Full.sf2`.
`--soundfont fluidr3` expects `tools/soundfonts/FluidR3_GM.sf2`. `--sf2 path/to/file.sf2` uses any
other soundfont. Both named soundfonts are MIT-licensed General MIDI banks, available for example
from Debian's `musescore-general-soundfont-lossless` and `fluid-soundfont-gm` packages.

## Generation options

`--guidance_scale` (default 3.0), `--temperature`, `--top_p`, `--top_k`, `--bars_per_phase 8`,
`--context_bars 4`. Metadata is sampled by the model unless you pin it with `--key "A minor"`,
`--time_signature 4/4`, `--bpm 70 --bpm 140` (one per phase), or `--instruments 0` (GM programs;
128 = drums).

## Known limitations (experiment notes)

- Mood words that are rare in the training captions (e.g. "sad", "anxious") are not followed
  reliably. Pinning key and tempo, or using more common descriptive words, helps.
- When the model picks an unusual instrument set itself, early checkpoints can get stuck
  stacking notes inside one bar. Pinning `--instruments` avoids this for now.
- Flash-Attention is unavailable in the Windows PyTorch build, so SDPA uses the
  memory-efficient kernel locally.
