import time

from fastapi import APIRouter

from app.core.logging import get_logger
from app.schemas import GenerateRequest, GenerateResponse
from app.services.generation_service import GenerationService

router = APIRouter(tags=['generate'])
logger = get_logger(__name__)


def create_generate_router(service: GenerationService) -> APIRouter:
    @router.post('/generate', response_model=GenerateResponse)
    def generate(request: GenerateRequest) -> GenerateResponse:
        start = time.perf_counter()
        response = service.generate(request)
        latency_ms = (time.perf_counter() - start) * 1000
        logger.info(
            'endpoint=/generate latency_ms=%.1f mode=%s input_len=%d tables=%d examples=%d output_len=%d',
            latency_ms,
            request.mode.value,
            len(request.user_query),
            len(response.used_tables),
            len(response.used_examples),
            len(response.generated_code),
        )
        return response

    return router
