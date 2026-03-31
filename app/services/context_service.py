from app.core.config import get_settings
from app.retrieval.catalog_repo import CatalogRepository
from app.retrieval.example_repo import ExampleRepository
from app.retrieval.schemas import CatalogTable, ExampleRecord
from app.retrieval.search import search_examples, search_tables


class ContextService:
    def __init__(self) -> None:
        settings = get_settings()
        self.catalog_repo = CatalogRepository(settings.catalog_file)
        self.example_repo = ExampleRepository(settings.examples_file)

    def get_context(
        self,
        query: str,
        mode: str,
        domain: str | None,
        max_examples: int,
        use_retrieval: bool,
    ) -> tuple[list[CatalogTable], list[ExampleRecord]]:
        if not use_retrieval:
            return [], []
        tables = self.catalog_repo.load()
        examples = self.example_repo.load()
        rel_tables = search_tables(query=query, tables=tables, domain=domain, top_k=4)
        rel_examples = search_examples(query=query, examples=examples, mode=mode, domain=domain, top_k=max_examples)
        return rel_tables, rel_examples
