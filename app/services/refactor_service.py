from app.core.config import get_settings
from app.llm.generator import GenerationConfig
from app.llm.loader import LlmProvider
from app.llm.prompts import build_refactor_prompt
from app.schemas import RefactorRequest, RefactorResponse


class RefactorService:
    def __init__(self, llm_provider: LlmProvider) -> None:
        self.llm_provider = llm_provider
        self.settings = get_settings()

    @staticmethod
    def parse_refactor(raw: str) -> tuple[str, list[str]]:
        code = raw.strip()
        improvements: list[str] = []
        if 'CODE:' in raw:
            after = raw.split('CODE:', 1)[1]
            if 'IMPROVEMENTS:' in after:
                code_part, imp_part = after.split('IMPROVEMENTS:', 1)
                code = code_part.strip()
                improvements = [line.strip('- ').strip() for line in imp_part.splitlines() if line.strip().startswith('-')]
            else:
                code = after.strip()
        return code, improvements

    def refactor(self, request: RefactorRequest) -> RefactorResponse:
        prompt = build_refactor_prompt(mode=request.mode.value, code=request.code)
        raw = self.llm_provider.generate(
            prompt,
            GenerationConfig(
                max_new_tokens=self.settings.max_new_tokens,
                temperature=self.settings.temperature,
                top_p=self.settings.top_p,
            ),
        )
        code, improvements = self.parse_refactor(raw)
        return RefactorResponse(refactored_code=code, improvements=improvements)
