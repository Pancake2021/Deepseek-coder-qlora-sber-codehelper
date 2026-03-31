#!/usr/bin/env bash
set -euo pipefail

BASE_MODEL="${TRAIN_BASE_MODEL:-deepseek-ai/deepseek-coder-1.3b-instruct}"
DATA_DIR="${TRAIN_DATA_DIR:-training/datasets}"
OUT_DIR="${TRAIN_OUTPUT_DIR:-training/artifacts/adapter}"
MERGED_DIR="${MERGED_OUTPUT_DIR:-training/artifacts/merged}"

python training/data_gen/generate_synthetic.py --out-dir "$DATA_DIR" --size "${SYNTH_SIZE:-200}" --seed "${SYNTH_SEED:-42}"
python training/train_qlora.py --base-model "$BASE_MODEL" --train-file "$DATA_DIR/train.jsonl" --val-file "$DATA_DIR/val.jsonl" --output-dir "$OUT_DIR" ${TRAIN_EXTRA_ARGS:-}
python training/eval.py --model-path "$OUT_DIR" --base-model "$BASE_MODEL" --test-file "$DATA_DIR/test.jsonl" --out-dir "${EVAL_OUT_DIR:-training/artifacts/eval}"
python training/merge_lora.py --base-model "$BASE_MODEL" --adapter-path "$OUT_DIR" --output-path "$MERGED_DIR"

echo "Train pipeline finished"
