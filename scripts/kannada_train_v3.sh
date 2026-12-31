#!/usr/bin/env bash
# Full v3 path: import all Rasa styles, merge with neutral features, annotate,
# then train with adversarial + wav2vec2 perceptual loss.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

PY=${PY:-python3}
RASA=${RASA:-data/rasa-kannada/Kannada}
WORK=${WORK:-data/kn}
REV=${REV:-632f55c7ac590219d41cd7adffce5b440e4604f5}
STEPS=${STEPS:-20000}
BATCH_FRAMES=${BATCH_FRAMES:-6000}
GAN_START=${GAN_START:-8000}
PERCEPTUAL_WEIGHT=${PERCEPTUAL_WEIGHT:-5}
MAX_SECONDS=${MAX_SECONDS:-7200}
START_V3_SOURCE=${START_V3_SOURCE:-weights/kannada-v2-step10000.pt}

complete() {
  "$PY" -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get("complete") else 1)' "$1" 2>/dev/null
}
mkdir -p "$WORK"

if [[ ! -f "$WORK/rasa24/rasa.json" ]]; then
  "$PY" -m kannada.rasa --inputs "$RASA"/train-*.parquet "$RASA"/test-*.parquet \
    --output "$WORK/rasa24" --styles WIKI CONV NEWS BOOK \
    --validation-permille 50 --test-permille 50
fi
for split in validation test train; do
  if ! complete "$WORK/features/$split.preparation.json"; then
    "$PY" -m kannada.prepare --inputs "$WORK/rasa24/$split.jsonl" --split "$split" \
      --output "$WORK/features" --workers "${PREPARE_WORKERS:-20}" --resume
  fi
done
if [[ ! -f "$WORK/rasa24_extra/rasa.json" ]]; then
  "$PY" -m kannada.rasa --inputs "$RASA"/train-*.parquet "$RASA"/test-*.parquet \
    --output "$WORK/rasa24_extra" --styles "PROPER NOUN" FEAR HAPPY ANGER DISGUST SURPRISE SAD INDIC ALEXA BB DIGI UMANG \
    --validation-permille 50 --test-permille 50
fi
for split in validation test train; do
  if ! complete "$WORK/features_extra/$split.preparation.json"; then
    "$PY" -m kannada.prepare --inputs "$WORK/rasa24_extra/$split.jsonl" --split "$split" \
      --output "$WORK/features_extra" --workers "${PREPARE_WORKERS:-20}" --resume
  fi
done
"$PY" scripts/kannada_merge_feature_sets.py --inputs "$WORK/features" "$WORK/features_extra" --output "$WORK/features_all"
if [[ ! -f "$WORK/start_v3.pt" ]]; then
  "$PY" scripts/kannada_from_alpa.py --source "$START_V3_SOURCE" --output "$WORK/start_v3.pt"
fi
if ! complete "$WORK/annotations_v3/annotations.json"; then
  "$PY" -m kannada.annotate --features "$WORK/features_all" --output "$WORK/annotations_v3" \
    --dataset-revision "$REV" --device "${DEVICE:-cuda}" --resume
fi
"$PY" -m kannada.train --train "$WORK/annotations_v3/train.jsonl" --validation "$WORK/annotations_v3/validation.jsonl" \
  --output "$WORK/run_v3" --device "${DEVICE:-cuda}" --init-from "$WORK/start_v3.pt" --new-data \
  --steps "$STEPS" --batch-frames "$BATCH_FRAMES" --max-batch 8 \
  --learning-rate 3e-4 --warmup 100 --teacher-hold 300 --teacher-ramp 300 \
  --gan-start "$GAN_START" --gan-ratio 0.7 --gan-ramp 3000 --feature-matching 30 \
  --perceptual-weight "$PERCEPTUAL_WEIGHT" \
  --validation-size 32 --save-every 500 --keep-every 10000 --log-every 10 --max-seconds "$MAX_SECONDS"
