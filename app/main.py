from fastapi import FastAPI

from app.api.routes_explain import create_explain_router
from app.api.routes_generate import create_generate_router
from app.api.routes_health import router as health_router
from app.api.routes_refactor import create_refactor_router
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.llm.loader import LlmProvider
from app.services.context_service import ContextService
from app.services.explain_service import ExplainService
from app.services.generation_service import GenerationService
from app.services.refactor_service import RefactorService

settings = get_settings()
configure_logging(settings.log_level)

llm_provider = LlmProvider()
context_service = ContextService()
generation_service = GenerationService(llm_provider, context_service)
explain_service = ExplainService(llm_provider)
refactor_service = RefactorService(llm_provider)

app = FastAPI(title='audit-code-assistant', version='0.1.0')
app.include_router(health_router)
app.include_router(create_generate_router(generation_service))
app.include_router(create_explain_router(explain_service))
app.include_router(create_refactor_router(refactor_service))
