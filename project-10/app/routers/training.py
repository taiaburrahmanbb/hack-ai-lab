"""API routes for classifier training."""

from fastapi import APIRouter, HTTPException

from app.models.schemas import TrainingRequest, TrainingResult
from app.services import store
from app.services.classifier import DistilledClassifier

router = APIRouter(prefix="/api/training", tags=["Training"])


@router.post("/", response_model=TrainingResult)
async def train_classifier(payload: TrainingRequest):
    """Train a linear classifier on a generation's synthetic data."""
    labeled_data = store.get_generation_labeled_data(payload.generation_id)
    if labeled_data is None:
        raise HTTPException(status_code=404, detail="Generation not found")

    gen = store.get_generation(payload.generation_id)

    classifier = DistilledClassifier()
    metrics = classifier.train(labeled_data, test_split=payload.test_split)

    model_name = payload.model_name or f"model_{gen['taxonomy_name'].replace(' ', '_').lower()}"

    entry = store.save_model(
        model=classifier,
        model_name=model_name,
        generation_id=payload.generation_id,
        taxonomy_id=gen["taxonomy_id"],
        metrics=metrics,
    )

    return {
        "model_id": entry["model_id"],
        "model_name": entry["model_name"],
        "generation_id": entry["generation_id"],
        "taxonomy_id": entry["taxonomy_id"],
        "metrics": metrics,
        "trained_at": entry["trained_at"],
    }


@router.get("/")
async def list_models():
    """List all trained models."""
    items = store.list_models()
    return {"models": items, "total": len(items)}


@router.get("/{model_id}")
async def get_model(model_id: str):
    """Get metadata for a trained model."""
    entry = store.get_model(model_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="Model not found")
    return entry
