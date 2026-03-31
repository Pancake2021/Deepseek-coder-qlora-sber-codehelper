from dataclasses import dataclass
from typing import Protocol


@dataclass
class GenerationConfig:
    max_new_tokens: int = 768
    temperature: float = 0.2
    top_p: float = 0.9


class LlmClient(Protocol):
    def generate(self, prompt: str, config: GenerationConfig) -> str:
        ...
