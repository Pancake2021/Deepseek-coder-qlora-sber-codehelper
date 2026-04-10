# Deepseek-coder-qlora-sber-codehelper

QLoRA fine-tuning pipeline and lightweight API assistant for SQL/PySpark generation in internal audit scenarios.

## Demo
![Demo](https://raw.githubusercontent.com/Pancake2021/Pancake2021/main/assets/torch-flicker.gif)

[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688.svg)](https://fastapi.tiangolo.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4-orange.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](./LICENSE)

## What this repo includes

- FastAPI endpoints: `/health`, `/generate`, `/explain`, `/refactor`
- Retrieval over internal `catalog.json` and `examples.json`
- Prompt builder for SQL/PySpark/Explain/Refactor
- qLoRA synthetic training pipeline: `generate -> train -> eval -> merge`
- Tracking integrations:
  - W&B (optional)
  - MLflow (optional)

## Architecture

```text
UI/Client -> FastAPI -> Retrieval -> Prompt Builder -> LLM
```

## Quick Start

### Local run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Run UI in another terminal:

```bash
streamlit run ui/streamlit_app.py
```

### Docker

```bash
cp .env.example .env
docker compose up --build
```

## qLoRA Training

### Recommended env

```bash
conda create -n audit-qlora python=3.11 -y
conda activate audit-qlora
pip install torch==2.4.1 transformers==4.45.2 peft==0.13.2 datasets==3.0.1 accelerate==1.0.1 sentencepiece==0.2.0 wandb==0.19.11 mlflow==2.16.2
```

### 1) Generate synthetic dataset

```bash
python training/data_gen/generate_synthetic.py --out-dir training/datasets --size 320 --edge-ratio 0.30
```

### 2) Train

```bash
python training/train_qlora.py \
  --base-model deepseek-ai/deepseek-coder-1.3b-instruct \
  --train-file training/datasets/train.jsonl \
  --val-file training/datasets/val.jsonl \
  --output-dir training/artifacts/adapter
```

### 3) Evaluate

```bash
python training/eval.py \
  --model-path training/artifacts/adapter \
  --base-model deepseek-ai/deepseek-coder-1.3b-instruct \
  --test-file training/datasets/test.jsonl \
  --out-dir training/artifacts/eval
```

### 4) Merge adapter with base model

```bash
python training/merge_lora.py \
  --base-model deepseek-ai/deepseek-coder-1.3b-instruct \
  --adapter-path training/artifacts/adapter \
  --output-path training/artifacts/merged
```

## Tracking Setup

### W&B

```bash
mkdir -p .secrets
cat > .secrets/wandb.env << 'EOF'
WANDB_API_KEY=your_key_here
WANDB_PROJECT=audit-code-assistant
WANDB_ENTITY=
USE_WANDB=true
EOF
chmod 600 .secrets/wandb.env
```

### MLflow

Run local tracking server:

```bash
mlflow server --host 0.0.0.0 --port 5000
```

Or use local file backend:

```bash
export USE_MLFLOW=true
export MLFLOW_TRACKING_URI=file:./mlruns
export MLFLOW_EXPERIMENT_NAME=audit-code-assistant
```

## Night Run

```bash
bash scripts/run_overnight_deepseek.sh
```

## Tests

```bash
pytest -q
python scripts/smoke_test.py
```

## License

[MIT](./LICENSE)
