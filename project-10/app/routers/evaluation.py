"""API routes for model evaluation."""

from datetime import datetime

from fastapi import APIRouter, HTTPException

from app.models.schemas import EvaluationRequest, EvaluationResult
from app.services import store
from app.services.evaluation import evaluate_classifier

router = APIRouter(prefix="/api/evaluation", tags=["Evaluation"])


@router.post("/", response_model=EvaluationResult)
async def evaluate_model(payload: EvaluationRequest):
    """Evaluate a model against its generation's held-out data."""
    classifier = store.load_classifier(payload.model_id)
    if classifier is None:
        raise HTTPException(status_code=404, detail="Model not found")

    labeled_data = store.get_generation_labeled_data(payload.generation_id)
    if labeled_data is None:
        raise HTTPException(status_code=404, detail="Generation not found")

    results = evaluate_classifier(classifier, labeled_data)

    return {
        "model_id": payload.model_id,
        "accuracy": results["accuracy"],
        "classification_report": results["classification_report"],
        "confusion_matrix": results["confusion_matrix"],
        "class_labels": results["class_labels"],
        "n_samples": results["n_samples"],
        "evaluated_at": datetime.utcnow().isoformat(),
    }
