import json
from pathlib import Path

from app.retrieval.schemas import ExampleRecord


class ExampleRepository:
    def __init__(self, path: Path) -> None:
        self.path = path

    def load(self) -> list[ExampleRecord]:
        if not self.path.exists():
            return []
        payload = json.loads(self.path.read_text(encoding='utf-8'))
        if isinstance(payload, dict):
            payload = [payload]
        return [ExampleRecord.model_validate(item) for item in payload]
