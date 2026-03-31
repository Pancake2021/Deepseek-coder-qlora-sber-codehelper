import json
from pathlib import Path

from app.retrieval.schemas import CatalogTable


class CatalogRepository:
    def __init__(self, path: Path) -> None:
        self.path = path

    def load(self) -> list[CatalogTable]:
        if not self.path.exists():
            return []
        payload = json.loads(self.path.read_text(encoding='utf-8'))
        if isinstance(payload, dict):
            payload = [payload]
        return [CatalogTable.model_validate(item) for item in payload]
