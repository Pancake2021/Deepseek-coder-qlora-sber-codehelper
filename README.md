# DeepSeek Coder qLoRA Sber CodeHelper

Легковесный MVP-проект внутреннего AI-ассистента для задач аудита и аналитики в банковском контуре.

[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688.svg)](https://fastapi.tiangolo.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4-orange.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](./LICENSE)

## Что умеет MVP

- Генерация SQL по текстовой задаче (`/generate`, mode=`sql`)
- Генерация PySpark каркаса (`/generate`, mode=`pyspark`)
- Explain кода (`/explain`)
- Refactor кода (`/refactor`)
- Простой retrieval по внутреннему catalog/examples
- qLoRA-пайплайн на синтетических данных (generate -> train -> eval -> merge)
- W&B трекинг для train/eval

## Архитектура

```text
UI/Client -> FastAPI -> Retrieval -> Prompt Builder -> LLM
```

- Retrieval: JSON catalog + JSON examples, keyword ranking
- LLM runtime: Transformers + LoRA + optional 4bit + mock fallback
- Training: synthetic data generator + single-stage SFT qLoRA + eval + merge

## Структура проекта

```text
.
├─ app/
│  ├─ api/
│  ├─ core/
│  ├─ llm/
│  ├─ retrieval/
│  ├─ services/
│  ├─ data/
│  ├─ main.py
│  └─ schemas.py
├─ ui/
├─ scripts/
├─ tests/
├─ training/
├─ Dockerfile
├─ docker-compose.yml
├─ requirements.txt
└─ .env.example
```

## Быстрый старт (локально)

### 1) Установка

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

### 2) Запуск API

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### 3) Запуск UI

```bash
streamlit run ui/streamlit_app.py
```

- API: `http://localhost:8000`
- UI: `http://localhost:8501` (если запускаете streamlit отдельно)

## Docker запуск

```bash
cp .env.example .env
docker compose up --build
```

## API примеры

### Health

```http
GET /health
```

Response:

```json
{"status":"ok"}
```

### Generate

```http
POST /generate
```

```json
{
  "mode": "sql",
  "user_query": "Найди клиентов с более чем 3 успешными транзакциями за последние 30 дней",
  "domain": "retail",
  "use_retrieval": true,
  "max_examples": 2
}
```

### Explain

```http
POST /explain
```

```json
{
  "mode": "sql",
  "code": "SELECT client_id, COUNT(*) FROM transactions GROUP BY client_id"
}
```

### Refactor

```http
POST /refactor
```

```json
{
  "mode": "sql",
  "code": "select * from t1 join t2 on t1.id=t2.id"
}
```

## qLoRA training (synthetic)

### Рекомендуемое окружение

```bash
conda create -n audit-qlora python=3.11 -y
conda activate audit-qlora
pip install torch==2.4.1 transformers==4.45.2 peft==0.13.2 datasets==3.0.1 accelerate==1.0.1 sentencepiece==0.2.0 wandb==0.19.11
```

### Настройка W&B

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

### 1) Синтетика

```bash
python training/data_gen/generate_synthetic.py --out-dir training/datasets --size 320 --edge-ratio 0.30
```

### 2) Обучение (DeepSeek Coder)

```bash
python training/train_qlora.py \
  --base-model deepseek-ai/deepseek-coder-1.3b-instruct \
  --train-file training/datasets/train.jsonl \
  --val-file training/datasets/val.jsonl \
  --output-dir training/artifacts/adapter
```

### 3) Eval

```bash
python training/eval.py \
  --model-path training/artifacts/adapter \
  --base-model deepseek-ai/deepseek-coder-1.3b-instruct \
  --test-file training/datasets/test.jsonl \
  --out-dir training/artifacts/eval
```

### 4) Merge

```bash
python training/merge_lora.py \
  --base-model deepseek-ai/deepseek-coder-1.3b-instruct \
  --adapter-path training/artifacts/adapter \
  --output-path training/artifacts/merged
```

### 5) Ночной pipeline

```bash
bash scripts/run_overnight_deepseek.sh
```

## Конфигурация

Ключевые env-переменные:

- Runtime: `MODEL_NAME`, `LORA_PATH`, `LOAD_IN_4BIT`, `DEVICE_MAP`, `MAX_NEW_TOKENS`, `TEMPERATURE`, `TOP_P`, `FORCE_MOCK`
- Retrieval: `CATALOG_PATH`, `EXAMPLES_PATH`
- Training: `TRAIN_BASE_MODEL`, `TRAIN_OUTPUT_DIR`, `TRAIN_DATA_DIR`, `LORA_R`, `LORA_ALPHA`, `LORA_DROPOUT`, `TRAIN_BATCH_SIZE`, `GRAD_ACCUM_STEPS`, `LEARNING_RATE`, `NUM_EPOCHS`, `MAX_SEQ_LEN`, `EVAL_STEPS`, `SAVE_STEPS`
- W&B: `USE_WANDB`, `WANDB_PROJECT`, `WANDB_ENTITY`, `WANDB_RUN_NAME`, `WANDB_TAGS`

## Тесты

```bash
pytest -q
python scripts/smoke_test.py
```

## Ограничения MVP

- Нет выполнения SQL/PySpark внутри системы
- Нет сложной multi-agent orchestration
- Нет продвинутой role-based auth
- Retrieval на JSON (SQLite/FAISS как следующий шаг)

## Roadmap

- Улучшение retrieval-ranking (hybrid BM25 + embeddings)
- Расширение синтетики и auto-curation
- Сравнение quality метрик между base vs tuned
- Поддержка model registry и версионирования артефактов

## Лицензия

[MIT](./LICENSE)
