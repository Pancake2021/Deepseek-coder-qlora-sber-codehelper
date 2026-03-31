import json
from pathlib import Path

from app.retrieval.schemas import CatalogTable


DEFAULT_CATALOG = Path('app/data/catalog/catalog.json')


def main() -> None:
    path = DEFAULT_CATALOG
    data = json.loads(path.read_text(encoding='utf-8'))
    validated = [CatalogTable.model_validate(item).model_dump(mode='json') for item in data]
    path.write_text(json.dumps(validated, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Catalog validated and rewritten: {path}')


if __name__ == '__main__':
    main()
