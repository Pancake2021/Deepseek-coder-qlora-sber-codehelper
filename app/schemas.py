from pydantic import BaseModel, Field, field_validator

from app.core.models import CodeMode, GenerationMode


class HealthResponse(BaseModel):
    status: str = 'ok'


class GenerateRequest(BaseModel):
    mode: GenerationMode
    user_query: str = Field(min_length=3, max_length=6000)
    domain: str | None = Field(default=None, max_length=128)
    use_retrieval: bool = True
    max_examples: int = Field(default=2, ge=1, le=5)

    @field_validator('user_query')
    @classmethod
    def _strip_query(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError('user_query must not be empty')
        return value


class GenerateResponse(BaseModel):
    status: str = 'ok'
    mode: GenerationMode
    generated_code: str
    notes: list[str] = Field(default_factory=list)
    used_tables: list[str] = Field(default_factory=list)
    used_examples: list[str] = Field(default_factory=list)


class ExplainRequest(BaseModel):
    mode: CodeMode
    code: str = Field(min_length=3, max_length=12000)


class ExplainResponse(BaseModel):
    status: str = 'ok'
    explanation: str


class RefactorRequest(BaseModel):
    mode: CodeMode
    code: str = Field(min_length=3, max_length=12000)


class RefactorResponse(BaseModel):
    status: str = 'ok'
    refactored_code: str
    improvements: list[str] = Field(default_factory=list)
