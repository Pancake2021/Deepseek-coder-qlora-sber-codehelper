from app.core.config import get_settings
from app.llm.generator import GenerationConfig
from app.llm.loader import LlmProvider
from app.llm.prompts import build_generation_prompt
from app.schemas import GenerateRequest, GenerateResponse
from app.services.context_service import ContextService


class GenerationService:
    def __init__(self, llm_provider: LlmProvider, context_service: ContextService) -> None:
        self.llm_provider = llm_provider
        self.context_service = context_service
        self.settings = get_settings()

    @staticmethod
    def parse_code_and_notes(raw: str) -> tuple[str, list[str]]:
        code = raw.strip()
        notes: list[str] = []
        if 'CODE:' in raw:
            after_code = raw.split('CODE:', 1)[1]
            if 'NOTES:' in after_code:
                code_part, notes_part = after_code.split('NOTES:', 1)
                code = code_part.strip()
                notes = [line.strip('- ').strip() for line in notes_part.splitlines() if line.strip().startswith('-')]
            else:
                code = after_code.strip()
        return code, notes

    def generate(self, request: GenerateRequest) -> GenerateResponse:
        tables, examples = self.context_service.get_context(
            query=request.user_query,
            mode=request.mode.value,
            domain=request.domain,
            max_examples=request.max_examples,
            use_retrieval=request.use_retrieval,
        )
        prompt = build_generation_prompt(
            mode=request.mode.value,
            user_query=request.user_query,
            tables=tables,
            examples=examples,
        )
        raw = self.llm_provider.generate(
            prompt,
            config=GenerationConfig(
                max_new_tokens=self.settings.max_new_tokens,
                temperature=self.settings.temperature,
                top_p=self.settings.top_p,
            ),
        )
        code, notes = self.parse_code_and_notes(raw)
        return GenerateResponse(
            mode=request.mode,
            generated_code=code,
            notes=notes,
            used_tables=[t.table_name for t in tables],
            used_examples=[e.id for e in examples],
        )
