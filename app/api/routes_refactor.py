import time

from fastapi import APIRouter

from app.core.logging import get_logger
from app.schemas import RefactorRequest, RefactorResponse
from app.services.refactor_service import RefactorService

router = APIRouter(tags=['refactor'])
logger = get_logger(__name__)


def create_refactor_router(service: RefactorService) -> APIRouter:
    @router.post('/refactor', response_model=RefactorResponse)
    def refactor(request: RefactorRequest) -> RefactorResponse:
        start = time.perf_counter()
        response = service.refactor(request)
        latency_ms = (time.perf_counter() - start) * 1000
        logger.info(
            'endpoint=/refactor latency_ms=%.1f mode=%s input_len=%d output_len=%d improvements=%d',
            latency_ms,
            request.mode.value,
            len(request.code),
            len(response.refactored_code),
            len(response.improvements),
        )
        return response

    return router
