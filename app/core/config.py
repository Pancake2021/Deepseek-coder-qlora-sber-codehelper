from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file='.env',
        env_file_encoding='utf-8',
        extra='ignore',
        protected_namespaces=('settings_',),
    )

    app_host: str = Field(default='0.0.0.0', alias='APP_HOST')
    app_port: int = Field(default=8000, alias='APP_PORT')
    log_level: str = Field(default='INFO', alias='LOG_LEVEL')

    model_name: str = Field(default='deepseek-ai/deepseek-coder-1.3b-instruct', alias='MODEL_NAME')
    lora_path: str = Field(default='/models/audit_lora', alias='LORA_PATH')
    load_in_4bit: bool = Field(default=True, alias='LOAD_IN_4BIT')
    device_map: str = Field(default='auto', alias='DEVICE_MAP')
    max_new_tokens: int = Field(default=768, alias='MAX_NEW_TOKENS')
    temperature: float = Field(default=0.2, alias='TEMPERATURE')
    top_p: float = Field(default=0.9, alias='TOP_P')
    force_mock: bool = Field(default=False, alias='FORCE_MOCK')

    catalog_path: str = Field(default='app/data/catalog/catalog.json', alias='CATALOG_PATH')
    examples_path: str = Field(default='app/data/examples/examples.json', alias='EXAMPLES_PATH')
    enable_faiss: bool = Field(default=False, alias='ENABLE_FAISS')

    train_base_model: str = Field(default='deepseek-ai/deepseek-coder-1.3b-instruct', alias='TRAIN_BASE_MODEL')
    train_output_dir: str = Field(default='training/artifacts', alias='TRAIN_OUTPUT_DIR')
    train_data_dir: str = Field(default='training/datasets', alias='TRAIN_DATA_DIR')
    lora_r: int = Field(default=16, alias='LORA_R')
    lora_alpha: int = Field(default=32, alias='LORA_ALPHA')
    lora_dropout: float = Field(default=0.05, alias='LORA_DROPOUT')
    train_batch_size: int = Field(default=2, alias='TRAIN_BATCH_SIZE')
    grad_accum_steps: int = Field(default=8, alias='GRAD_ACCUM_STEPS')
    learning_rate: float = Field(default=2e-4, alias='LEARNING_RATE')
    num_epochs: int = Field(default=1, alias='NUM_EPOCHS')
    max_seq_len: int = Field(default=1024, alias='MAX_SEQ_LEN')
    eval_steps: int = Field(default=50, alias='EVAL_STEPS')
    save_steps: int = Field(default=50, alias='SAVE_STEPS')

    @property
    def catalog_file(self) -> Path:
        return Path(self.catalog_path)

    @property
    def examples_file(self) -> Path:
        return Path(self.examples_path)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
