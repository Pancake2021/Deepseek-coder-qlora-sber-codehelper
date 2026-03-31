from pydantic import BaseModel, Field


class CatalogColumn(BaseModel):
    name: str
    type: str
    description: str | None = None


class CatalogTable(BaseModel):
    table_name: str
    domain: str
    description: str
    columns: list[CatalogColumn] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class ExampleRecord(BaseModel):
    id: str
    mode: str
    domain: str | None = None
    instruction: str
    code: str
