from __future__ import annotations

from fastapi import APIRouter

from app.core.service import get_service
from app.schemas import HealthResponse, PredictionRequest, PredictionResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    service = get_service()
    return HealthResponse(status="ok", model_loaded=service.model is not None)


@router.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest) -> PredictionResponse:
    service = get_service()
    prompt, output = service.predict(payload)
    return PredictionResponse(
        task=payload.task,
        prompt=prompt,
        output=output,
        model_name=service.model_name,
    )
