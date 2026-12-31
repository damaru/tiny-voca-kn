#!/usr/bin/env bash
# Full neutral-style Kannada fine-tune path: Rasa neutral shards -> v2 checkpoint.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

PY=${PY:-python3}
RASA=${RASA:-data/rasa-kannada/Kannada}
WORK=${WORK:-data/kn}
REV=${REV:-632f55c7ac590219d41cd7adffce5b440e4604f5}
START=${START:-$WORK/start_v2.pt}
START_SOURCE=${START_SOURCE:-weights/alpa-v0.2.pt}
ANN=${ANN:-$WORK/annotations_v2}
RUN=${RUN:-$WORK/run_v2}

mkdir -p "$WORK"
if [[ ! -f "$START" ]]; then
  "$PY" scripts/kannada_from_alpa.py --source "$START_SOURCE" --output "$START"
fi
if [[ ! -f "$WORK/rasa24/rasa.json" ]]; then
  "$PY" -m kannada.rasa --inputs "$RASA"/train-*.parquet "$RASA"/test-*.parquet \
    --output "$WORK/rasa24" --styles WIKI CONV NEWS BOOK \
    --validation-permille 50 --test-permille 50
fi
for split in validation test train; do
  if ! "$PY" -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get("complete") else 1)' "$WORK/features/$split.preparation.json" 2>/dev/null; then
    "$PY" -m kannada.prepare --inputs "$WORK/rasa24/$split.jsonl" --split "$split" --output "$WORK/features" --workers "${PREPARE_WORKERS:-20}" --resume
  fi
done
if ! "$PY" -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get("complete") else 1)' "$ANN/annotations.json" 2>/dev/null; then
  "$PY" -m kannada.annotate --features "$WORK/features" --output "$ANN" \
    --dataset-revision "$REV" --device "${DEVICE:-cuda}" --resume
fi
"$PY" -m kannada.train --train "$ANN/train.jsonl" --validation "$ANN/validation.jsonl" \
  --output "$RUN" --device "${DEVICE:-cuda}" --init-from "$START" --new-data \
  --steps "${STEPS:-20000}" --batch-frames "${BATCH_FRAMES:-6000}" --max-batch 8 \
  --learning-rate 3e-4 --warmup 100 --teacher-hold 300 --teacher-ramp 300 \
  --gan-start 100000 --validation-size 32 --save-every 500 --keep-every 10000 \
  --log-every 10 --max-seconds "${MAX_SECONDS:-7200}"
