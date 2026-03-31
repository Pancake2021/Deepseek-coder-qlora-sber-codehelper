from app.core.config import get_settings
from app.llm.generator import GenerationConfig
from app.llm.loader import LlmProvider
from app.llm.prompts import build_explain_prompt
from app.schemas import ExplainRequest, ExplainResponse


class ExplainService:
    def __init__(self, llm_provider: LlmProvider) -> None:
        self.llm_provider = llm_provider
        self.settings = get_settings()

    def explain(self, request: ExplainRequest) -> ExplainResponse:
        prompt = build_explain_prompt(mode=request.mode.value, code=request.code)
        raw = self.llm_provider.generate(
            prompt,
            GenerationConfig(
                max_new_tokens=min(self.settings.max_new_tokens, 400),
                temperature=self.settings.temperature,
                top_p=self.settings.top_p,
            ),
        )
        if 'EXPLANATION:' in raw:
            explanation = raw.split('EXPLANATION:', 1)[1].split('RISKS:', 1)[0].strip()
        else:
            explanation = raw.strip()
        return ExplainResponse(explanation=explanation)
