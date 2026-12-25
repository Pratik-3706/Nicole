# Nicole LXM

> **Experimental.** Work in progress: models are still being trained and outputs are not yet
> production quality.

**Nicole LXM 1.0** is a solo text-to-piano model built on a **Wave–Particle Piano Architecture**.
Describe a piece in plain English (e.g. `"calm classical piano building into a dark dramatic climax"`),
and it generates a single-track solo piano MIDI file rendered to `.wav`.

## Architecture (`Nicole LXM 1.0`)

- **Structured Dual-Clock Event Particles (`core/particles.py`):** One atomic event per step
  (`BAR`, `NOTE`, `PEDAL`, `EOS`) with exact beat grid (24 ticks/quarter), expressive rubato offset,
  2-hand voice tagging, 88 keys, velocity, duration, and stateful half-pedal (`CC64` 5-level + `CC67`).
- **88-String & Multi-Pedal Physics Field (`core/physics.py`):** Parallel `cummax` piecewise-analytic
  string decay, sympathetic overtone coupling, and Plomp–Levelt roughness/pedal-mud readout.
- **3:1 Hybrid Wave–Particle Backbone (`core/wave_blocks.py`):** Musical-time oscillatory
  Gated-DeltaNet wave layers ($O(N)$ training, $O(1)$ inference state) interleaved with GQA particle
  attention (2D beat/pitch RoPE + gated text cross-attention).
- **Text & Emotion Trajectory (`core/conditioning.py`):** Offline `flan-t5-large` encoder + CLAP
  anchor compressed by a Q-Former, plus a continuous 10-axis per-bar emotion/texture wave planner
  for seamless single-pass mood transitions.
- **Collapse Head (`core/model.py`):** Factorized causal event head with pre-strike physics decay,
  a 1D pitch-interval convolution, and roughness-aware pedal prediction.

| Preset | Layers | `d_model` | Context | Target GPU |
|---|---|---|---|---|
| `lite` | 12 (9W + 2L + 1G) | 512 | 2048 | Laptop / smoke tests |
| `base` | 16 (12W + 2L + 2G) | 768 | 4096 | L2 / L4 (24 GB), A100 (40 GB) |
| `pro` | 20 (15W + 3L + 2G) | 1024 | 8192 | A100 (80 GB) |

## Project Structure

```
core/
  common.py         # paths, musical constants, key/archive helpers
  particles.py      # dual-clock event codec, voice tagging, bar waves
  physics.py        # 88-string + pedal acoustic wave field
  wave_blocks.py    # Gated-DeltaNet wave layers + GQA particle attention
  conditioning.py   # Flan-T5 Q-Former + emotion trajectory planner
  model.py          # NicoleModel + WaveParticleCollapseHead
  dataset.py        # memory-mapped ParticleDataset
pipeline/
  prep.py           # extract solo piano MIDIs with continuous pedals
  preprocess.py     # particles, augmentation, offline Flan-T5 + CLAP
  train.py          # BF16/FP16 two-stage training with atomic checkpoints
  generate.py       # single-pass text -> solo piano MIDI / WAV
eval/
  checks.py         # split, pedal, pitch, and roundtrip checks
  metrics.py        # musical + pedal-roughness + hand-span metrics
  verify.py         # equivalence, gradient, causality, overfit & cache tests
notebooks/
  train_colab.ipynb # Colab training notebook (A100 / L2 / L4)
```

## Quick Start

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

python eval/verify.py --preset lite

python pipeline/prep.py --meta <metadata.jsonl> --tar <midi_archive.tar.gz>
python pipeline/preprocess.py
python eval/checks.py

# Stage 1: music + physics pre-training
python pipeline/train.py --run lxm1/stage1 --preset base --epochs 6

# Stage 2: text + trajectory fine-tuning
python pipeline/train.py --run lxm1/stage2 --preset base --epochs 3 \
                         --text_only --init_from runs/lxm1/stage1/ckpt_ep005

# Generate MIDI + WAV
python pipeline/generate.py --ckpt runs/lxm1/stage2/ckpt_ep002 \
                            --text "calm classical piano building into a dark dramatic climax" \
                            --bars 16 --sf2 path/to/soundfont.sf2 --out outputs/sample
```
