# Deepseek-coder-qlora-sber-codehelper

QLoRA fine-tuning pipeline for adapting a code model to assistant-style tasks.

## Demo
![Demo](https://raw.githubusercontent.com/Pancake2021/Pancake2021/main/assets/torch-flicker.gif)

## How to run
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train.py
```

## Results
- Reduced GPU requirements via QLoRA/PEFT.
- Reproducible training configuration and evaluation scripts.
- Better instruction-following on code assistance tasks.
