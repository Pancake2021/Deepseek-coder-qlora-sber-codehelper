#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="audit-qlora"
BASE_MODEL="deepseek-ai/deepseek-coder-1.3b-instruct"
DATA_DIR="training/datasets"
OUT_DIR="training/artifacts/adapter_deepseek_overnight"
EVAL_DIR="training/artifacts/eval_deepseek_overnight"
MERGED_DIR="training/artifacts/merged_deepseek_overnight"
SECRETS_FILE=".secrets/wandb.env"

if [[ -f "$SECRETS_FILE" ]]; then
  set -a
  source "$SECRETS_FILE"
  set +a
fi

export USE_WANDB="${USE_WANDB:-true}"
export WANDB_PROJECT="${WANDB_PROJECT:-audit-code-assistant}"
export WANDB_RUN_NAME="${WANDB_RUN_NAME:-deepseek-overnight-$(date +%Y%m%d_%H%M)}"
export USE_MLFLOW="${USE_MLFLOW:-false}"
export MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-}"
export MLFLOW_EXPERIMENT_NAME="${MLFLOW_EXPERIMENT_NAME:-audit-code-assistant}"
export MLFLOW_RUN_NAME="${MLFLOW_RUN_NAME:-deepseek-overnight-$(date +%Y%m%d_%H%M)}"

# 1) synthetic dataset: total=320 -> train=256/val=32/test=32
/Users/glebpankeev/miniforge3/bin/conda run -n "$ENV_NAME" python training/data_gen/generate_synthetic.py \
  --out-dir "$DATA_DIR" \
  --size 320 \
  --edge-ratio 0.30 \
  --seed 42

# 2) overnight qLoRA train (~9h on current MPS speed)
/Users/glebpankeev/miniforge3/bin/conda run -n "$ENV_NAME" python training/train_qlora.py \
  --base-model "$BASE_MODEL" \
  --train-file "$DATA_DIR/train.jsonl" \
  --val-file "$DATA_DIR/val.jsonl" \
  --output-dir "$OUT_DIR" \
  --num-epochs 1.0 \
  --batch-size 1 \
  --grad-accum 1 \
  --max-seq-len 128 \
  --eval-steps 256 \
  --save-steps 64 \
  --device mps

# 3) lightweight eval in the morning (small max_new_tokens)
/Users/glebpankeev/miniforge3/bin/conda run -n "$ENV_NAME" python training/eval.py \
  --model-path "$OUT_DIR" \
  --base-model "$BASE_MODEL" \
  --test-file "$DATA_DIR/test.jsonl" \
  --out-dir "$EVAL_DIR" \
  --max-new-tokens 64

# 4) merge adapter + base
/Users/glebpankeev/miniforge3/bin/conda run -n "$ENV_NAME" python training/merge_lora.py \
  --base-model "$BASE_MODEL" \
  --adapter-path "$OUT_DIR" \
  --output-path "$MERGED_DIR"

printf "Done: %s\n" "$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
