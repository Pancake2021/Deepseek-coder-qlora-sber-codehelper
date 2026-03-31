import json
from pathlib import Path

from app.retrieval.search import tokenize

EXAMPLES_PATH = Path('app/data/examples/examples.json')
OUTPUT_PATH = Path('app/data/seed/example_index.json')


def main() -> None:
    examples = json.loads(EXAMPLES_PATH.read_text(encoding='utf-8'))
    index = {}
    for item in examples:
        for token in set(tokenize(f"{item['instruction']} {item['code']}")):
            index.setdefault(token, []).append(item['id'])
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Example index saved: {OUTPUT_PATH}')


if __name__ == '__main__':
    main()
