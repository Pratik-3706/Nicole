# Nicole LXM

> **Experimental.** Work in progress: models are still being trained and outputs are not yet
> production quality.

**Nicole LXM** is a text-to-piano model. You describe a piece in words, for example
`"calm classical piano which goes dark and dramatic"`, and it writes a **solo piano MIDI file**,
optionally rendered to `.wav`. It generates piano only: no other instruments, no drums.

## Naming

Models are named **`Nicole LXM X.Y`**, e.g. `Nicole LXM 0.1`, `Nicole LXM 3.1`.

- **X** is the generation: architecture, tokenizer or training-data changes.
- **Y** is the revision within a generation: retraining or fine-tuning.

The current generation is **Nicole LXM 0.x**.

## How it works

- **Data:** piano parts extracted from a captioned MIDI corpus, with sustain pedal kept.
  Splits follow the corpus' own train/test split.
- **Tokens:** REMI with 88 keys, sustain pedal, chords, tempo and time signature, plus BPE.
  Each sequence starts with key / time-signature / tempo control tokens.
- **Model:** decoder-only Transformer (RoPE, RMSNorm, SwiGLU). Text goes through a frozen CLAP
  encoder and becomes soft prefix tokens. Classifier-free guidance is supported.
- **Training:** two stages. Stage 1 learns piano music; stage 2 fine-tunes on pieces whose captions
  describe them. Training is FP16 with gradient checkpointing, and checkpoints are saved regularly
  and resume exactly (`--resume latest`).
- **Generation:** single prompts or phased mood transitions. Output is checked to be a single piano
  track.

| Script | Purpose |
|---|---|
| `piano_prep.py` | extract piano parts → `data/prep_piano/` |
| `piano_preprocess.py` | BPE, transposition augmentation, caption variants, CLAP → `data/processed_piano/` |
| `piano_checks.py` | data integrity audit (splits, sustain, vocabulary) |
| `train.py` | training (stage 1 / stage 2) |
| `generate.py` | text → piano MIDI / WAV |
| `piano_eval.py` | musical metrics vs. real held-out pieces |

## Quick start

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

python piano_prep.py --meta <metadata.jsonl> --tar <midi_archive.tar.gz>
python piano_preprocess.py
python piano_checks.py

# stage 1: music
python train.py --run lxm/stage1 --proc data/processed_piano --max_len 2048 --epochs 3
# stage 2: text
python train.py --run lxm/stage2 --proc data/processed_piano --max_len 2048 --epochs 2 \
                --text_only --init_from runs/lxm/stage1/ckpt_ep002

python generate.py --ckpt runs/lxm/stage2/ckpt_ep001 --text "calm classical piano which goes dark" \
                   --sf2 path/to/soundfont.sf2 --out outputs/sample
```

Useful generation options: `--key "A minor"`, `--bpm 70 --bpm 140` (one per phase),
`--guidance_scale`, `--temperature`, `--top_p`, `--bars_per_phase`.

## Compute

| Setup | Model | Peak VRAM | Speed (measured) |
|---|---|---|---|
| 4 GB laptop GPU (RTX 2050) | 30M, 2,048-token context | 1.7 GB | ~9–13k tokens/s |
| 4 GB laptop GPU (RTX 2050) | 98M (12 layers, d=768), 2,048-token context | 2.0 GB | ~4.9k tokens/s |

One training epoch is about 400M tokens. The 30M model trains locally; the 98M model is meant for a
cloud GPU (Colab L4 / A100). Each 98M checkpoint, with its optimizer state, is about 1.2 GB.
