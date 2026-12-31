# Kannada tiny-voca: adapting Alpa to Kannada

**Technical report (interim, version 1)**  
**Date:** 30 December 2026  
**Status:** v3 complete (expressive/command styles + adversarial and perceptual losses); interim report updated with v3 results

## Abstract

This report describes the work so far on a Kannada text-to-speech model built from
tiny-voca’s 4.5-million-parameter architecture. The approach follows
[Alpa](https://alpa.blog/report/), which converted tiny-voca to Sanskrit by rewriting
its phoneme and stress lookup tables and fine-tuning on the AI4Bharat Rasa corpus.
Kannada shares most of Alpa’s phoneme inventory, so the first Kannada model reused
Alpa’s 47-symbol vocabulary directly. Listening tests exposed two gaps in that shared
inventory: short/long `e` and `o` were collapsed into one token each, and dental `ಲ`
and retroflex `ಳ` shared the same token. A second version expanded the vocabulary to
50 symbols (`e_short`, `o_short`, and `L`) and corrected the aligner label mapping,
raising the accepted training data from 7.1 hours to 28.7 hours. An independent
Kannada speech recogniser (IndicConformer, 120M) measured 2.08% character error and
15.80% word error for the step-10k checkpoint on 40 held-out clips, against 2.17% and
17.53% for the human recordings. Training beyond about 10k steps on the same 28.7
hours did not improve validation or recogniser scores. A sibilance artifact heard in
one test sentence was traced to the shared waveform correction, reduced with a −4 dB
sibilant gain, and then replaced by clean 5–10 kHz band-limited noise shaped by the
predicted envelope. At the time of writing, training is running on the remaining
expressive, proper-noun and command styles of Rasa Kannada (21.1 raw hours), with
tiny-voca’s adversarial loss and an added wav2vec2-base perceptual feature loss.

## 1. Introduction

tiny-voca is a 4.5-million-parameter English TTS model trained from scratch. It has
two voices, outputs 24 kHz mono audio in 10.7 ms frames (`hop = 256`), and uses a
source-filter waveform generator rather than a neural vocoder. Alpa showed that the
English-specific part of the model is concentrated in two small lookup tables
(`tokens.weight` and `stress.weight`), and that the rest of the network transfers to a
new language after a short fine-tune on recordings. The Alpa technical report,
`alpa-v0.2.pt`, and its source code were the starting point for this work.

Kannada is a Dravidian language written in Kannada script. Its phonology differs from
Sanskrit in two ways that matter here:

- Kannada distinguishes short and long mid vowels (`ಎ`/`ಏ`, `ಒ`/`ಓ`); Sanskrit `e` and
  `o` are long only.
- Kannada has a retroflex lateral `ಳ`, separate from dental `ಲ`; the shared Alpa
  inventory had no retroflex-lateral token.

Kannada also has aspirated stops and retroflex stops/nasals/sibilants, which Alpa’s
inventory already represents.

## 2. Data

The recordings are AI4Bharat’s [Rasa](https://huggingface.co/datasets/ai4bharat/Rasa)
Kannada configuration, CC BY 4.0, at revision
`632f55c7ac590219d41cd7adffce5b440e4604f5`. The Kannada release contains 66 Parquet
shards (about 17 GB), 30,912 utterances, and 54.61 hours of 48 kHz mono audio from one
female and one male speaker.

| Style | Utterances | Hours |
|---|---:|---:|
| WIKI | 6,650 | 18.81 |
| CONV | 5,679 | 6.20 |
| NEWS | 1,601 | 4.27 |
| BOOK | 2,593 | 4.20 |
| PROPER NOUN | 6,255 | 3.35 |
| ANGER | 993 | 2.28 |
| DISGUST | 990 | 2.25 |
| FEAR | 1,029 | 2.24 |
| HAPPY | 1,015 | 2.19 |
| SURPRISE | 978 | 2.16 |
| SAD | 953 | 2.16 |
| INDIC | 726 | 2.13 |
| ALEXA | 693 | 0.61 |
| UMANG | 220 | 0.60 |
| DIGI | 239 | 0.59 |
| BB | 298 | 0.57 |
| **Total** | **30,912** | **54.61** |

The first two versions trained on the four neutral reading styles (`WIKI`, `CONV`,
`NEWS`, `BOOK`): 16,523 utterances and 33.49 raw hours. The import step resamples to
24 kHz, peak-normalises to 0.95, writes FLAC, and splits by the phoneme sequence of
the text (hash bucket), not by Rasa’s original train/test files, so every reading of a
sentence by either voice stays in the same split.

Neutral import retained **16,286** clips: 14,677 train, 768 validation, 841 test.
Rejected rows were mostly digits, Latin letters or characters outside the Kannada
front end (202), with a few too long, too short, or over the token/frame limit.
The remaining-style import retained **14,138** clips: 12,667 train, 730 validation and
741 test; 251 were left out (29 unknown characters, 16 too long, 206 too short).

## 3. Front end and token inventory

### 3.1 Zero-shot Alpa vocabulary (v1)

The first Kannada front end emitted Alpa’s 47 tokens directly:

- independent vowels with inherent vowel rules for Kannada consonants, vowel signs and
  virama;
- aspirated stops written as plain stop + `h` (`ಖ → k h`, `ಘ → g h`, etc.), as in Alpa;
- anusvara assimilated to the following stop’s nasal class, or `m` at a pause;
- syllable weight in the place of English stress: heavy (guru) for long vowels,
  anusvara/visarga, or two or more following consonants; light (laghu) otherwise;
- punctuation and utterance boundaries as explicit zero-duration-capable tokens;
- unsupported characters (digits, Latin letters, rare symbols) reported in
  `Phonemized.unknown`, causing the import or annotation to reject the row.

Zero-shot synthesis with `alpa-v0.2.pt` on `ನಮಸ್ಕಾರ, ಇದು ಕನ್ನಡ ಪರೀಕ್ಷೆ.` produced
2.23 s (female) and 2.93 s (male) WAV files without loading any Kannada data. The
zero-shot model was intelligible enough to establish the path, but two token collisions
limited quality.

### 3.2 Expanded vocabulary (v2)

The inventory was extended from 47 to 50 symbols, keeping all 47 Alpa indices unchanged
and appending three tokens:

| New token | Kannada source | Replaces / maps to | Initial row |
|---|---|---|---|
| `e_short` | `ಎ`, sign `ೆ` | previously shared `e` | copy of `e` |
| `o_short` | `ಒ`, sign `ೊ` | previously shared `o` | copy of `o` |
| `L` | `ಳ`, `ೞ` | previously shared `l` | `0.7·l + 0.3·q` |

Existing `e` and `o` now mean long `ಏ`/`ಓ`. Vowel length is also reflected in the
syllable-weight feature, but the tokens are now distinct. Kannada `ಲ` remains `l`;
`ಳ` is `L`. The new rows were initialised from the current trained Kannada rows rather
than random values.

### 3.3 Text handling details

Text is normalised with NFC. Zero-width joiners, Kannada nukta, BOM and unrelated
combining marks are ignored; quotes are removed; spaced hyphens become a pause; a few
punctuation marks (`/`, `;`, `:`, dashes, ellipsis) become commas; `।`, `.` and `|`
become the danda token `|`. Parenthesised editorial text is removed. Kannada and
ASCII digits and Latin letters are left as unknown and reject the utterance rather
than being guessed. The split of the first run came from the phoneme sequence, not raw
text.

## 4. Alignment

The annotation layer uses the same multilingual phoneme recogniser as Alpa and
tiny-voca: `facebook/wav2vec2-lv-60-espeak-cv-ft`, revision
`ae45363bf3413b374fecd9dc8bc1df0e24c3b7f4`. CTC Viterbi alignment produces phoneme
onsets at 20 ms resolution; onsets are mapped to 10.7 ms acoustic frames, silence is
assigned to pause-capable tokens, and QC rejects weak alignments.

### 4.1 What went wrong in v1

The first Kannada run mapped tokens to Kannada-specific IPA labels that exist in the
recogniser vocabulary (`a → ɐ`, `w → ʈ`, `q → ɖ`, `R → ɳ`, `c → c`, `j → ɟ`, `Y → ɲ`,
`S → ɕ`, `z → ʂ`). Although the labels exist in the vocabulary, this mapping caused
very low-confidence emissions on the real Rasa recordings: **72% of training clips
were rejected**, mostly `weak_alignment` (10,237) and `low_confidence` (3,617), leaving
only 4,147 clips / 7.14 h for training.

### 4.2 Fix in v2

The v2 run reverted the aligner to Alpa’s high-acceptance label mapping
(`w → t`, `q → d`, `R → n`, `c → tʃ`, `j → dʒ`, `Y → n`, `S → z → ʃ`,
`a → a`, `o → oː`, etc.) while keeping the model tokens distinct. The two new
short-vowel tokens map to `e` and `o`, and `L` maps to `l`; the recogniser only needs
to locate boundaries, not distinguish the model’s token identities.

Result: **13,991 train clips / 28.718 h accepted** (686 rejected; 95.3%), 723
validation clips / 1.444 h, 798 test clips / 1.554 h. Timing probes on accepted data
showed vowel-to-voiceless voicing flips within 2 frames on 76.3% (female) and 77.5%
(male) of boundaries; fricative-to-vowel flips within 2 frames on 92.1% (female) and
91.6% (male).

## 5. Model and training

The model is the unmodified Alpa/tiny-voca architecture: a 4-block text encoder, a
duration/pause predictor, a 2-block prosody transformer, a 5-block acoustic transformer
and the 25,862-parameter source-filter waveform head, with 4,537,291 inference
parameters (184 tensors). The two voices are named `female` and `male`.

### 5.1 v1

- Start: `alpa-v0.2.pt`, 47 symbols.
- Data: 4,147 accepted neutral clips / 7.14 h.
- Training: 8,000 steps, batch 6,000 frames, AdamW (β = 0.8, 0.99), LR 3e-4, 100
  warm-up steps, teacher forcing 300 steps hold + 300 ramp, adversarial stage off.
- Time: 326 s on one RTX 4090 (~30 steps/s).
- Saved: `data/kn/run/inference.pt`.

Listening to v1 samples exposed short/long mid-vowel confusion and weak `ಲ`/`ಳ`
separation. The first fix was to expand the tokens (Section 3.2), not to train longer.

### 5.2 v2

- Start: v1 checkpoint expanded from 47 to 50 rows.
- Data: 13,991 accepted neutral clips / 28.718 h.
- Training: 20,000 steps, batch 6,000 frames, max 8 utterances, LR 3e-4, warm-up 100,
  teacher hold/ramp 300/300, adversarial stage off.
- Time: 738 s for 19,620 steps (~27–32 steps/s) on the RTX 4090.
- Saved: `data/kn/run_v2/inference.pt` (step 20,000); step-10k exported as
  `data/kn/run_v2/inference_10k.pt`.

Validation metrics:

| Step | Predicted mel | Predicted STFT | Teacher-forced mel | Teacher-forced STFT | Pitch error (°st) | Voicing acc. |
|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 0.6058 | 1.3037 | 0.5591 | 1.2360 | 1.70 | 0.9627 |
| 5,000 | 0.5909 | 1.2899 | 0.5675 | 1.2572 | 1.59 | 0.9619 |
| 8,000 | **0.5859** | 1.2865 | 0.5678 | 1.2625 | 1.64 | 0.9654 |
| 10,000 | 0.5891 | 1.2835 | 0.5707 | 1.2607 | 1.57 | 0.9648 |
| 15,000 | 0.6128 | 1.3044 | 0.5950 | 1.2823 | 1.54 | 0.9641 |
| 20,000 | 0.5876 | 1.2860 | 0.5729 | 1.2676 | 1.56 | 0.9657 |

Training loss fell from about 9.7 to 8.94 while validation flattened after about
8,000–10,000 steps, indicating that further steps on the same 28.7 hours mainly fit the
training set. Duration length error also drifted from 0.050–0.054 around steps
5k–10k to 0.092 at step 20k.

### 5.3 v3 (completed)

The v3 run adds the remaining expressive, proper-noun and command styles (14,138
imported clips, 21.12 raw hours) and turns on two training improvements:

1. **Adversarial loss** from tiny-voca, starting at step 8,000: multi-period and
   multi-resolution discriminators, `--gan-ratio 0.7`, 3,000-step ramp,
   `--feature-matching 30`. The discriminator loss is used by the existing
   `Discriminators` module in `kannada/losses.py`.
2. **Perceptual feature loss**: frozen first three layers of `facebook/wav2vec2-base`
   on 0.5 s aligned crops of generated and real waveforms, mean absolute feature
   distance at weight 5. Implemented in `kannada/train.py` as an optional
   `--perceptual-weight`; validated by a smoke step.

The run starts from the v2 step-10k weights expanded into the 50-symbol inventory,
trains 20,000 steps with batch 6,000 frames, and uses the same learning-rate schedule.
It completed on 31 December 2026 (exit 0, ~33 min on the RTX 4090; ~30 steps/s
before GAN, ~10 steps/s during GAN).

The combined annotation accepted **24,245 train clips / 45.973 h** (11,149 female,
13,096 male), 1,285 validation clips / 2.444 h and 1,404 test clips / 2.568 h. Of
27,344 train clips, 3,099 were rejected (11.3%): weak alignment 2,446, low confidence
1,976, overlong phone 65, vowels not voiced 62, implausible rate 22.

Validation metrics: before the GAN stage, predicted mel reached 0.5907 at step 8k;
after GAN started at 8k it degraded to a peak of ~0.615 and partially recovered to
0.6043 at step 20k (teacher-forced mel 0.5901, STFT 1.3141, pitch error 1.629 st,
voicing accuracy 0.9643, duration-length error 0.0716). Perceptual loss stayed
around 0.133–0.139. The adversarial stage therefore trades spectral validation loss
for perceptual naturalness; listening and intelligibility tests are needed to choose
between the pre-GAN step-8k and final step-20k checkpoints.

## 6. Evaluation

### 6.1 Independent ASR

An independent Kannada ASR – `sulabhkatiyar/indicconformer-120m-onnx`
(revision `16f1697d0631c9bb88e371fca24577efe0aa8617`), CPU ONNX Runtime – transcribed 40
held-out neutral test clips (20 female, 20 male) and the corresponding human
recordings. CER and WER were computed after NFC/casefold normalisation and character /
word edit distance; punctuation and whitespace are removed for CER.

| Audio | CER | WER |
|---|---:|---:|
| Human Rasa recordings | 2.17% | 17.53% |
| v2 step 10,000 | 2.08% | 15.80% |
| v2 step 20,000 | 2.38% | 17.10% |
| v3 step 8,000 (combined data, pre-GAN) | **2.02%** | **14.72%** |
| v3 step 20,000 (GAN + perceptual) | 2.38% | 16.02% |

The v3 rows use the same 40-clip protocol on the v3 combined test set (the earlier
v2 rows were evaluated on the neutral v2 test set; the human baseline is repeated
here for context). v3 pre-GAN is the best ASR result; the final GAN/perceptual model
is slightly worse by ASR but may improve naturalness. The recogniser therefore reaches
human-recording error rates on this small test set.
These numbers measure intelligibility, not naturalness: vowel quality, stress,
timbre and sibilance are largely invisible to character error rate. The 40-clip
sample is also small and the ASR has its own bias; the result should be treated as a
sanity check, not a benchmark.

### 6.2 Perceptual/listening observations

Samples were generated and judged by a Kannada listener (the user). The listener
confirmed that the v2 vowel and `ಲ`/`ಳ` contrast samples were improved over v1, then
reported that sentence 9 (`ಸೊಪ್ಪು ಮತ್ತು ಸೋಪು ಬೇರೆ ಬೇರೆ.`) had excessive sibilance.

The cause was an interaction with the inherited inference correction `Polish`:

- The default 4 dB treble lift (from 2 kHz, full from 5 kHz) plus the noise branch
  made `/s/` frames very bright.
- A first fix attenuated sibilant/affricate frames by 4 dB (`sibilant_db = -4.0`).
  The listener judged this “ok”, but heard a residual trill/vibration.
- Analysis found frame-rate flutter in the sibilant noise envelope (about 93.75 Hz,
  the acoustic frame rate). Low-passing, frame-RMS smoothing and acoustic-frame
  smoothing were compared, but the cleanest result came from replacing each sibilant
  run with band-limited white noise shaped by the predicted frame envelope, with a
  2 ms crossfade. Bands 3–9 kHz, 4–9 kHz and 5–10 kHz were compared; the listener
  chose **5–10 kHz**.

After listening tests for `ಫ` and `ಶ`, the default `Polish` was refined without
retraining:

- `treble = 0.0` (the inherited 4 dB treble lift made voiceless `p` bursts and
  aspiration sound like a labiodental `f`).
- Clean 5–10 kHz noise replacement now applies only to the plain `s` token
  (`ಸ`): `sibilant_db = -4.0`, `hiss_smooth = 3`, `hiss_clean = True`,
  `hiss_clean_low = 5000`, `hiss_clean_high = 10000`. `ಶ` (`S`), `ಷ` (`z`) and
  `ಚ` (`c`) keep the model's learned sibilant noise with the Polish shaping
  (no 5–10 kHz replacement), because forcing the high band made them sound like
  a bright `s`/noisy sh. Vowels and other sounds are untouched.

These are inference-time corrections and required no retraining.

### 6.3 Where the samples are

- `data/kn/samples_vowels_v2_fixed/` — 12 vowel/`l`–`ಳ` contrast sentences × female/male
- `data/kn/samples_more_v2_fixed/` — 10 general sentences × female/male
- `data/kn/samples_vowels_v2_fix/` — sentence-9 comparison variants (2/4/6 dB,
  smoothing, low-pass, clean-noise bands)
- `data/kn/samples_10k_compare/` — step-10k vs step-20k hand-check clips
- `data/kn/samples_v3/` — v3 final model: neutral, vowel/`ಲ`-`ಳ`, and expressive/command samples (female/male)
- `data/kn/samples_v3_8k/` — v3 pre-GAN step-8k comparison samples for the same texts
- `data/kn/samples_vowels/` — earlier v1 vowel set, for comparison

## 7. Lessons

1. **A label present in the recogniser vocabulary is not necessarily a good alignment
   label.** Kannada-specific IPA labels caused 72% rejection; Alpa’s costly-learned
   common-label map brought rejection to ~5%. The model tokens remain distinct.
2. **Token collisions cannot be fixed by training alone.** Short/long `e`/`o` and
   `ಲ`/`ಳ` needed separate rows; training the shared rows for 8k steps did not
   separate them adequately for the listener.
3. **Validation loss is the right stopping signal.** ASR error and validation mel
   both plateaued by about 10k steps; the 20k model was slightly worse by ASR despite
   lower training loss.
4. **Frame-rate artifacts can hide behind loud consonants.** The trill became
   audible only after sibilance attenuation; replacing the learned sibilant noise with
   simple band-limited noise was cleaner than post-equalisation.
5. **ASR error is not a naturalness score.** The recogniser read the synthetic test
   set slightly better than human recordings while the listener still heard vowel and
   sibilant flaws.

## 8. Reproducing the work so far

The working tree contains the following files (all paths relative to the repository
root). Python environment: Python 3.12, PyTorch 2.16 + CUDA 13.2, transformers 4.57,
librosa, soundfile, pyarrow, onnxruntime.

| File | Purpose |
|---|---|
| `kannada/text.py` | Kannada front end, 50-symbol inventory |
| `kannada/config.py` | 24 kHz config, `vocab_size = 50`, voices `female`/`male` |
| `kannada/align.py` | wav2vec2 CTC aligner and aligner label map |
| `kannada/annotate.py` | resumable annotation/QC layer |
| `kannada/prepare.py` | acoustic features with 20-worker process pool |
| `kannada/rasa.py` | Rasa Parquet → 24 kHz FLAC manifests |
| `kannada/model.py` | Alpa/tiny-voca model with inference-time `Polish` and clean hiss |
| `kannada/train.py` | trainer with optional GAN and wav2vec2 perceptual loss |
| `kannada/infer.py` | CLI/API inference |
| `scripts/kannada_from_alpa.py` | builds a step-0 checkpoint from 47- or 50-symbol source |
| `scripts/kannada_merge_feature_sets.py` | merges neutral and extra feature sets |
| `scripts/kannada_train.sh` | v1/v2 path (neutral styles, no GAN) |
| `scripts/kannada_train_v3.sh` | extra styles + GAN + perceptual training |
| `scripts/kannada_cer_eval.py` | independent IndicConformer CER/WER evaluation |
| `weights/alpa-v0.2.pt` | starting Alpa checkpoint (source weights) |
| `weights/wav2vec2-base/` | local frozen feature encoder for perceptual loss |
| `data/indic-asr/kn/` | IndicConformer Kannada ONNX model and vocab |

Key commands used:

```bash
# 1. Dataset (neutral styles)
python -m kannada.rasa --inputs data/rasa-kannada/Kannada/*.parquet \
  --output data/kn/rasa24 --styles WIKI CONV NEWS BOOK \
  --validation-permille 50 --test-permille 50
for split in validation test train; do
  python -m kannada.prepare --inputs data/kn/rasa24/$split.jsonl \
    --split $split --output data/kn/features --workers 20 --resume
done
python -m kannada.annotate --features data/kn/features \
  --output data/kn/annotations_v2 \
  --dataset-revision 632f55c7ac590219d41cd7adffce5b440e4604f5 --device cuda

# 2. Start checkpoint (expand 47 -> 50 tokens)
python scripts/kannada_from_alpa.py --source data/kn/run/inference.pt \
  --output data/kn/start_v2.pt

# 3. v2 training
python -m kannada.train --train data/kn/annotations_v2/train.jsonl \
  --validation data/kn/annotations_v2/validation.jsonl --output data/kn/run_v2 \
  --device cuda --init-from data/kn/start_v2.pt --new-data \
  --steps 20000 --batch-frames 6000 --max-batch 8 --learning-rate 3e-4 \
  --warmup 100 --teacher-hold 300 --teacher-ramp 300 --gan-start 100000

# 4. Inference (clean 5-10 kHz hiss default)
python -m kannada.infer --checkpoint data/kn/run_v2/inference.pt \
  --voice female --text "ನಮಸ್ಕಾರ, ಇದು ಕನ್ನಡ ಪರೀಕ್ಷೆ." --output out.wav
```

Remaining expressive/command styles and v3 settings are in
`scripts/kannada_train_v3.sh`:

```bash
PREPARE_WORKERS=22 STEPS=20000 GAN_START=8000 PERCEPTUAL_WEIGHT=5 \
  ./scripts/kannada_train_v3.sh
```

## 9. Limitations

- The model has two fixed voices and no voice cloning.
- Everything trained so far (v1/v2) is from the four neutral Rasa styles; expressive
  and command styles are only in the pending v3 run.
- Digits and Latin text are rejected rather than normalised to number words;
  proper-noun and news text containing digits/Latin is lost.
- Kannada vowel length and retroflex lateral are represented by separate tokens now,
  but the perceptual quality of those contrasts has not been measured with a large
  listener panel. Only one fluent listener has judged samples.
- The ASR evaluation used 40 clips from one corpus and a single 120M model; it is a
  sanity check, not a generalisation benchmark.
- The clean-hiss replacement is a heuristic inference correction; it discards the
  network’s learned sibilant envelope after preserving its smoothed RMS shape.
- The model derives from Alpa (Apache-2.0), which itself derives from tiny-voca
  (Apache-2.0); Rasa is CC BY 4.0.

## 10. v3 results and remaining listening check

The v3 results are recorded in Sections 5.3 and 6.1. The remaining step before a
release choice is listening comparison between `data/kn/run_v3/step-00008000.pt`
(pre-GAN, best ASR: 2.02% CER / 14.72% WER) and
`data/kn/run_v3/inference.pt` (final GAN+perceptual: 2.38% CER / 16.02% WER) using
`data/kn/samples_v3_8k/` versus `data/kn/samples_v3/`. If the final model’s perceptual
gain does not outweigh its ASR loss, the step-8k checkpoint is the safer release;
otherwise the final checkpoint is preferred. Both are 50-symbol, female/male models
trained on the combined 45.97 h accepted corpus.

## Credits and licences

- **tiny-voca** by Muhammed Nazeem, Apache-2.0: architecture, model, trainer, data
  pipeline and evaluator.
- **Alpa** by Ekansh Srivastva, Apache-2.0: the Sanskrit conversion, token/aligner
  code and inference `Polish` correction; `alpa-v0.2.pt` was the starting checkpoint.
- **AI4Bharat Rasa** (CC BY 4.0): Kannada speech recordings.
- **wav2vec2-lv-60-espeak-cv-33-ft**: alignment recogniser; **wav2vec2-base**:
  perceptual feature encoder.
- **IndicConformer-120M ONNX** (`sulabhkatiyar/indicconformer-120m-onnx`): independent
  Kannada ASR used only for evaluation.
