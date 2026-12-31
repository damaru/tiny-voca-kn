# tiny-voca-kn

A two-voice **Kannada** text-to-speech model built by adapting
[tiny-voca](https://github.com/n4ze3m/tiny-voca) / [Alpa](https://alpa.blog/report/)
to Kannada. The inference model has **4,532,299 parameters** (4.5M), runs at
24 kHz on CPU or GPU, and speaks Kannada script with two voices (`female`,
`male`).

This repository contains the training code, reproducible training scripts,
inference checkpoints (PyTorch `.pt` and GGUF `.gguf`), technical report, and
training/evaluation artifacts. The raw Rasa audio is **not** included; see
[Data](#data).


For a complete description of the adaptation, see the technical report:
[`reports/kannada-report.md`](reports/kannada-report.md) /
[`reports/kannada-report.pdf`](reports/kannada-report.pdf).

## Voice samples

Generated from `weights/kannada-v3-step20000.pt` with the fixed default inference pipeline:

- ▶ [Female showcase — play in browser](https://github.com/damaru/tiny-voca-kn/raw/main/samples/showcase_female.mp3)
- ▶ [Male showcase — play in browser](https://github.com/damaru/tiny-voca-kn/raw/main/samples/showcase_male.mp3)
- ▶ [Both voices — play in browser](https://github.com/damaru/tiny-voca-kn/raw/main/samples/showcase_all.mp3)
- [Showcase sentence list](samples/showcase_sentences.txt)

> GitHub strips `<audio>` / `<video>` tags from README files, so inline
> players are not available on the repository page; the links above open the
> raw MP3s directly in the browser player. Alternatively [download the
> MP3s](samples/).

## Training logs (proof of work)

Raw pipeline and import logs are archived under [`reports/training-logs/`](reports/training-logs/):

- [v1 pipeline log](reports/training-logs/pipeline-v1.log)
- [v2 neutral-style pipeline log](reports/training-logs/pipeline-v2.log)
- [v3 combined-style pipeline log](reports/training-logs/pipeline-v3.log)
- [Neutral style import log](reports/training-logs/import-neutral.log)
- [Extra style import log](reports/training-logs/import-extra.log)

Each pipeline run ends with `EXIT=0`. See [`reports/training-logs/README.md`](reports/training-logs/README.md) for details.

## Highlights

- 50-symbol Kannada/Alpa phoneme inventory, including separate short/long mid
  vowels (`e_short`/`e`, `o_short`/`o`) and retroflex lateral `L` (`ಳ`).
- Rule-based Kannada frontend (Kannada script → tokens + syllable weights), no
  external G2P engine at inference.
- Two voices: `female`, `male`.
- Rasa Kannada training data: neutral styles (33.49 raw h) and all styles
  (54.61 raw h; neutral + expressive/proper-noun/command styles).
- v3 adds **adversarial loss** and a frozen **wav2vec2-base perceptual loss**.
- Inference-time Kannada corrections (`Polish`: pitch smoothing, syllable
  weighting, sibilant/clean-hiss treatment).
- Optional phoneme/viseme alignment and per-frame prosody export
  (`json`, `srt`, `vtt`, `TextGrid`, `csv`, `tsv`).

## Checkpoints

| File | Description | Notes |
|---|---|---|
| `weights/kannada-v3-step20000.pt` | Final v3 model (GAN + perceptual, 20k steps) | 45.97 h combined data; max naturalness candidate |
| `weights/kannada-v3-step8000.pt` | v3 pre-GAN checkpoint (8k steps) | Best ASR: 2.02% CER / 14.72% WER; best validation |
| `weights/kannada-v2-step10000.pt` | v2 neutral-only checkpoint (10k steps) | Initialization for v3; 28.72 h neutral |
| `weights/alpa-v0.2.pt` | Upstream Alpa source checkpoint | Used to initialize v2 |

All `.pt` files are inference-format checkpoints and can be loaded by
`kannada.infer`. Each Kannada checkpoint also has a matching GGUF file:
`kannada-v2-step10000.gguf`, `kannada-v3-step8000.gguf` and
`kannada-v3-step20000.gguf` (the Alpa source is `.pt` only). Large mid-training
snapshots (180–200 MB) are not committed; `scripts/kannada_train_v3.sh`
recreates them.


### GGUF format

The `.gguf` files are GGUF v3 with all 184 model tensors stored as F32 under
`model/<name>` in the tiny-voca/Alpa packed order (`tokens`, `stress` (syllable
weight), `voices`, `frame_voices`, encoder/prosody/acoustic stacks, duration
and vocoder heads). Metadata includes:

- `general.architecture = tiny-voca-kn`, `general.file_type = 0` (F32)
- `tokenizer.ggml.tokens` — the 50 Kannada/Alpa symbols, with BOS/EOS/PAD/UNK IDs
- `tinyvoca.voices` — `["female", "male"]`
- `tinyvoca.phone_ids`, `tinyvoca.vowel_ids`
- `tinyvoca.sample_rate`, `tinyvoca.hop`, `pitch_reference_hz`, `f0_min`,
  `f0_max`, `harmonic_limit`, `max_tokens`, `max_frames`
- `tinyvoca.config` and `tinyvoca.polish` — the model config and inference
  Polish settings as JSON strings (`treble = 0`, clean 5–10 kHz hiss only for
  `s`; `hiss_clean_tokens = ["s"]`, `p_lowpass_hz = 2000`, adaptive
  female aspiration balance `asp_h_gain = 0.2`, `asp_p_gain = 2.0`)
- `tinyvoca.step` and `tinyvoca.source_checkpoint`

The files were verified tensor-for-tensor against the `.pt` checkpoints
(shapes reversed to GGUF dim order, exact F32 payload match). Convert any
inference checkpoint yourself with:

```bash
python scripts/kannada_export_gguf.py \
  --checkpoint weights/kannada-v3-step20000.pt \
  --output weights/kannada-v3-step20000.gguf
```

The Craft tiny-voca port uses a separate custom `TVKN` `.bin` format (via
`scripts/kannada_export_craft.py`); a Craft GGUF Kannada loader is not yet
implemented.

### Results

Independent Kannada ASR (IndicConformer-120M ONNX) on 40 held-out clips from
the v3 test set:

| Audio | CER | WER |
|---|---:|---:|
| Human Rasa recordings | 2.17% | 17.53% |
| v2 step-10k (neutral-only) | 2.08% | 15.80% |
| v3 step-8k (pre-GAN) | **2.02%** | **14.72%** |
| v3 step-20k (GAN + perceptual) | 2.38% | 16.02% |

Validation metrics for v3: predicted mel 0.6043 at 20k vs 0.5907 at 8k
(spectral validation degrades during GAN while perceptual loss stays ~0.137);
pitch error improved to ~1.52–1.63 st and voicing accuracy ~0.964. Listen to
the two v3 candidates when choosing a release checkpoint: the pre-GAN 8k model
has the best ASR, while the final 20k model may sound more natural.

## Quick start: inference

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torchaudio numpy soundfile
# (transformers/scipy/librosa/pyarrow are only needed for training/evaluation)
```

Synthesize:

```bash
PYTHONPATH=. python -m kannada.infer \
  --checkpoint weights/kannada-v3-step20000.pt \
  --text "ನಮಸ್ಕಾರ, ಇದು ಕನ್ನಡ ಪರೀಕ್ಷೆ." \
  --voice female \
  --output out.wav
```

Use `--plain` to disable inference corrections and hear the raw model.
Use `--device cuda` to run on GPU.

### Alignment, visemes and prosody

Outputs are derived from the model's predicted token durations
(24 kHz, `hop = 256` = 10.667 ms/frame):

```bash
PYTHONPATH=. python -m kannada.infer \
  --checkpoint weights/kannada-v3-step20000.pt \
  --text "ನಮಸ್ಕಾರ, ಇದು ಕನ್ನಡ ಪರೀಕ್ಷೆ." --voice female \
  --output out.wav \
  --align out.TextGrid --align-format auto --align-units both \
  --prosody out_prosody.csv --prosody-format auto
```

| Option | Values |
|---|---|
| `--align PATH` | phoneme/viseme alignment output |
| `--align-format` | `auto`, `json`, `srt`, `vtt`, `textgrid`, `csv`, `tsv` |
| `--align-units` | `phonemes`, `visemes`, `both` (default) |
| `--prosody PATH` | per-frame prosody output |
| `--prosody-format` | `auto`, `json`, `csv`, `tsv` |

- JSON alignment includes `phonemes`, merged `visemes`, and `prosody`.
- `--align-units both` with SRT/VTT labels cues as `symbol [viseme]`.
- TextGrid has `phonemes` and/or `visemes` IntervalTiers.
- Prosody fields: `frame, time, f0_hz, voiced, energy, log_f0, voiced_logit,
  energy_log`.
- Viseme classes: `sil, open, front, round, labiodental, bilabial, dental,
  retroflex, velar, palatal, glottal, trill`.

## Data

The model trains on the Kannada configuration of
[AI4Bharat Rasa](https://huggingface.co/datasets/ai4bharat/Rasa) (CC BY 4.0;
revision `632f55c7ac590219d41cd7adffce5b440e4604f5`). Rasa is gated: accept the
terms on Hugging Face and authenticate first.

```bash
hf download ai4bharat/Rasa --repo-type dataset --include "Kannada/*" \
  --local-dir data/rasa-kannada
```

This downloads 66 Parquet shards (~17 GB): 30,912 utterances / 54.61 hours.
Styles used by v2 (neutral): `WIKI CONV NEWS BOOK` (33.49 h raw).
All remaining styles are added in v3: `PROPER NOUN FEAR HAPPY ANGER DISGUST
SURPRISE SAD INDIC ALEXA BB DIGI UMANG` (21.12 h raw).

The import step resamples to 24 kHz mono FLAC, normalizes peaks, splits by
phoneme hash, and rejects unsupported text (digits, Latin, etc.). Accepted:
- v2 neutral: 13,991 train clips / **28.718 h**, 723 validation, 798 test.
- v3 combined: 24,245 train clips / **45.973 h**, 1,285 validation, 1,404 test.

## Training

Requirements (GPU recommended; CPU feature extraction is parallelized):

```bash
pip install -r requirements.txt
```

`weights/wav2vec2-base` is optional; if absent, the perceptual-loss encoder is
loaded from `facebook/wav2vec2-base` on demand. Set `WAV2VEC_MODEL` to use a
local directory. `scripts/kannada_export_craft.py` only needs the `kannada` package and PyTorch.

### v3 (all styles, GAN + perceptual loss) — recommended full path

This script imports neutral and extra styles, extracts features, merges them,
annotates the combined dataset, starts from `weights/kannada-v2-step10000.pt`,
and trains 20,000 steps with GAN from step 8,000 and perceptual weight 5:

```bash
# Rasa shards at data/rasa-kannada/Kannada/*.parquet
PREPARE_WORKERS=22 DEVICE=cuda ./scripts/kannada_train_v3.sh
```

Useful environment overrides: `RASA`, `WORK`, `PY`, `STEPS`, `BATCH_FRAMES`,
`GAN_START`, `PERCEPTUAL_WEIGHT`, `DEVICE`, `MAX_SECONDS`,
`START_V3_SOURCE`.

On our RTX 4090 setup: extra feature extraction was ~1 h CPU, combined
annotation a few minutes, and 20k training steps ~33 min (about 10 steps/s
during GAN).

### v2 (neutral only) — baseline path

```bash
DEVICE=cuda ./scripts/kannada_train.sh
```

This imports `WIKI CONV NEWS BOOK`, prepares features, annotates to
`data/kn/annotations_v2`, and trains 20,000 steps from `weights/alpa-v0.2.pt`
without GAN. The `kannada_train_v3.sh` script starts from
`weights/kannada-v2-step10000.pt` by default so you do not need to rerun v2 to
reproduce v3.

### Export a training snapshot

Training snapshots (`step-*.pt`) contain optimizer/critic state and are not
directly inference checkpoints. Convert one with:

```bash
PYTHONPATH=. python scripts/export_inference.py \
  --input data/kn/run_v3/step-00008000.pt \
  --output weights/my-checkpoint.pt
```

### Export for the Craft tiny-voca port

```bash
PYTHONPATH=. python scripts/kannada_export_craft.py \
  --checkpoint weights/kannada-v3-step20000.pt \
  --output tiny-voca-kn.bin
```

The `.bin` format is the custom `TVKN` binary used by the Craft port (not GGUF).

## Repository layout

```text
kannada/                 Python package (frontend, data, model, training, inference, alignment)
scripts/
  kannada_train.sh       neutral-style import -> prepare -> annotate -> train
  kannada_train_v3.sh    all-style full v3 pipeline (GAN + perceptual)
  export_inference.py    training snapshot -> inference checkpoint
  kannada_export_gguf.py inference checkpoint -> GGUF v3 (F32)
  kannada_from_alpa.py   initialize 50-symbol checkpoint from Alpa/v2
  kannada_cer_eval.py    IndicConformer CER/WER evaluation (needs external indic_asr helper)
  experiment_kannada_te_baseline.py  rejected Telugu-preview baseline experiment
  wav2mp3.sh             WAV-to-MP3 helper
  kannada_merge_feature_sets.py
  kannada_export_craft.py
weights/                 inference checkpoints + Alpa source
samples/                 female/male showcase MP3s and sentence list
reports/
  training-logs/         raw import/pipeline/training logs (proof of work)
  kannada-report.md/pdf  technical report
  annotations_v2/v3_summary.json
  run_v2/v3_metrics.jsonl and recipe.json
  asr_results.json       independent ASR summary
requirements.txt
LICENSE
```

## Known limitations

- Two fixed voices; no voice cloning.
- Kannada/text frontend rejects digits and Latin letters rather than
  normalizing them to number words.
- Independent ASR used 40 clips and one 120M model; it measures intelligibility
  rather than naturalness.
- v3 final (GAN/perceptual) trades spectral validation and some ASR for
  perceptual naturalness; compare both v3 checkpoints before release.
- Full inference Polish/clean-hiss corrections live in `kannada/model.py` and
  `kannada/infer.py`; the Craft port is a separate project and currently
  implements the core model without full Polish.
- The report and evaluation were done on Rasa Kannada; other Kannada domains
  or speakers may need additional data.

## Licensing and credits

- **tiny-voca** by Muhammed Nazeem — Apache-2.0 (architecture, trainer, data
  pipeline, evaluator).
- **Alpa** by Ekansh Srivastva — Apache-2.0 (Sanskrit conversion, tokenizer
  design, inference `Polish`, `alpa-v0.2.pt` source weights).
- **AI4Bharat Rasa** — CC BY 4.0 (speech data; not redistributed here).
- **facebook/wav2vec2-base** — perceptual feature encoder (MIT).
- **facebook/wav2vec2-lv-60-espeak-cv-ft** — alignment recognizer used during
  annotation.
- **IndicConformer-120M ONNX** (`sulabhkatiyar/indicconformer-120m-onnx`) —
  independent Kannada ASR used for evaluation. To rerun
  `scripts/kannada_cer_eval.py`, place its `kn/model.onnx` and `kn/vocab.json`
  under `data/indic-asr/` and point `INDIC_ASR_DIR` at the
  multilingual-browser-tts `pipeline` directory (for its `indic_asr.py`
  helper); the recorded scores are in `reports/asr_results.json`.

Code in this repository is released under the Apache-2.0 License; see
[`LICENSE`](LICENSE).
