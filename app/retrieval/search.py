import re
from collections import Counter

from app.retrieval.schemas import CatalogTable, ExampleRecord

TOKEN_RE = re.compile(r"[a-zA-Zа-яА-Я0-9_]+")


def tokenize(text: str) -> list[str]:
    return [x.lower() for x in TOKEN_RE.findall(text)]


def _score_tokens(query_tokens: list[str], text: str) -> float:
    if not text:
        return 0.0
    hay_tokens = tokenize(text)
    if not hay_tokens:
        return 0.0
    q = Counter(query_tokens)
    h = Counter(hay_tokens)
    overlap = sum(min(q[t], h[t]) for t in q)
    return overlap / (len(set(query_tokens)) + 1)


def search_tables(query: str, tables: list[CatalogTable], domain: str | None = None, top_k: int = 4) -> list[CatalogTable]:
    query_tokens = tokenize(query)
    scored: list[tuple[float, CatalogTable]] = []
    for table in tables:
        text = ' '.join(
            [
                table.table_name,
                table.domain,
                table.description,
                ' '.join(c.name for c in table.columns),
                ' '.join(c.description or '' for c in table.columns),
                ' '.join(table.notes),
            ]
        )
        score = _score_tokens(query_tokens, text)
        if domain and table.domain.lower() == domain.lower():
            score += 0.8
        if score > 0:
            scored.append((score, table))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [table for _, table in scored[:top_k]]


def search_examples(
    query: str,
    examples: list[ExampleRecord],
    mode: str,
    domain: str | None = None,
    top_k: int = 2,
) -> list[ExampleRecord]:
    query_tokens = tokenize(query)
    scored: list[tuple[float, ExampleRecord]] = []
    for example in examples:
        if example.mode.lower() != mode.lower():
            continue
        text = f'{example.instruction} {example.code}'
        score = _score_tokens(query_tokens, text)
        if domain and example.domain and example.domain.lower() == domain.lower():
            score += 0.5
        if score > 0:
            scored.append((score, example))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in scored[:top_k]]
