import time

from fastapi import APIRouter

from app.core.logging import get_logger
from app.schemas import ExplainRequest, ExplainResponse
from app.services.explain_service import ExplainService

router = APIRouter(tags=['explain'])
logger = get_logger(__name__)


def create_explain_router(service: ExplainService) -> APIRouter:
    @router.post('/explain', response_model=ExplainResponse)
    def explain(request: ExplainRequest) -> ExplainResponse:
        start = time.perf_counter()
        response = service.explain(request)
        latency_ms = (time.perf_counter() - start) * 1000
        logger.info(
            'endpoint=/explain latency_ms=%.1f mode=%s input_len=%d output_len=%d',
            latency_ms,
            request.mode.value,
            len(request.code),
            len(response.explanation),
        )
        return response

    return router
