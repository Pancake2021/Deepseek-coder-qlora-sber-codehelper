from __future__ import annotations

import os
from dataclasses import dataclass

from app.core.config import get_settings
from app.core.logging import get_logger
from app.llm.generator import GenerationConfig, LlmClient

logger = get_logger(__name__)


class MockLlmClient:
    def generate(self, prompt: str, config: GenerationConfig) -> str:
        lower = prompt.lower()
        if 'explanation:' in lower or 'объясни' in lower:
            return (
                'EXPLANATION:\nКод выполняет выборку/трансформацию данных и возвращает агрегированный результат.\n'
                'RISKS:\n- Требуется проверка фильтров и окон\n- Проверьте корректность ключей join'
            )
        if 'improvements:' in lower or 'рефакторинг' in lower:
            return (
                'CODE:\nSELECT t1.*\nFROM t1\nJOIN t2 ON t1.id = t2.id\n'
                'IMPROVEMENTS:\n- Добавлено форматирование\n- Нормализованы алиасы'
            )
        code = (
            'WITH filtered AS (\n'
            '  SELECT client_id, trx_dt, amount\n'
            '  FROM transactions\n'
            "  WHERE status = 'SUCCESS'\n"
            ')\n'
            'SELECT client_id, COUNT(*) AS trx_cnt\n'
            'FROM filtered\n'
            'GROUP BY client_id;'
        )
        return f'CODE:\n{code}\nNOTES:\n- Использована таблица transactions\n- Проверить бизнес-определение SUCCESS'


@dataclass
class TransformersLlmClient:
    model: object
    tokenizer: object

    def generate(self, prompt: str, config: GenerationConfig) -> str:
        import torch

        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        inputs = self.tokenizer(prompt, return_tensors='pt')
        inputs = {k: v.to(device) for k, v in inputs.items()}
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=config.max_new_tokens,
            do_sample=config.temperature > 0,
            temperature=config.temperature,
            top_p=config.top_p,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return text[len(prompt) :].strip() if text.startswith(prompt) else text.strip()


def load_transformers_client() -> TransformersLlmClient:
    settings = get_settings()
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    quantization_config = None
    if settings.load_in_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type='nf4',
        )

    tokenizer = AutoTokenizer.from_pretrained(settings.model_name, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        settings.model_name,
        device_map=settings.device_map,
        quantization_config=quantization_config,
        trust_remote_code=True,
    )

    if settings.lora_path and os.path.exists(settings.lora_path):
        model = PeftModel.from_pretrained(model, settings.lora_path)
        logger.info('Loaded LoRA adapter from %s', settings.lora_path)
    else:
        logger.warning('LoRA path not found: %s. Continuing with base model.', settings.lora_path)

    return TransformersLlmClient(model=model, tokenizer=tokenizer)


class LlmProvider:
    def __init__(self) -> None:
        self.client: LlmClient
        settings = get_settings()
        if settings.force_mock:
            logger.info('FORCE_MOCK=true, using mock backend.')
            self.client = MockLlmClient()
            return

        try:
            self.client = load_transformers_client()
            logger.info('Loaded transformers backend successfully.')
        except Exception as exc:  # pragma: no cover
            logger.warning('Failed to load real model. Falling back to mock backend. reason=%s', exc)
            self.client = MockLlmClient()

    def generate(self, prompt: str, config: GenerationConfig) -> str:
        return self.client.generate(prompt=prompt, config=config)
