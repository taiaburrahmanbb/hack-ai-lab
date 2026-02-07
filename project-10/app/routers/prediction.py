"""API routes for running predictions."""

from fastapi import APIRouter, HTTPException

from app.models.schemas import PredictionRequest, PredictionResult
from app.services import store

router = APIRouter(prefix="/api/prediction", tags=["Prediction"])


@router.post("/", response_model=PredictionResult)
async def predict(payload: PredictionRequest):
    """Classify texts using a trained model."""
    classifier = store.load_classifier(payload.model_id)
    if classifier is None:
        raise HTTPException(status_code=404, detail="Model not found")

    predictions = classifier.predict(payload.texts)

    return {
        "model_id": payload.model_id,
        "predictions": predictions,
        "count": len(predictions),
    }
