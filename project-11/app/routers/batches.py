"""API routes for hypothesis batch management."""

from fastapi import APIRouter, HTTPException
from app.models.schemas import HypothesisBatch
from app.services import store

router = APIRouter(prefix="/api/batches", tags=["Batches"])


@router.get("/")
async def list_batches():
    return {"batches": store.list_batches(), "total": len(store.list_batches())}


@router.get("/{batch_id}")
async def get_batch(batch_id: str):
    data = store.get_batch(batch_id)
    if data is None:
        raise HTTPException(404, "Batch not found")
    return data


@router.post("/", status_code=201)
async def create_batch(payload: HypothesisBatch):
    bid = payload.metadata.batch_id or f"batch_{len(store.list_batches()) + 1:03d}"
    data = {
        "metadata": payload.metadata.model_dump(mode="json"),
        "hypotheses": [h.model_dump(mode="json") for h in payload.hypotheses],
    }
    data["metadata"]["batch_id"] = bid
    store.save_batch(bid, data)
    return {"batch_id": bid, "hypothesis_count": len(payload.hypotheses)}


@router.delete("/{batch_id}")
async def delete_batch(batch_id: str):
    if not store.delete_batch(batch_id):
        raise HTTPException(404, "Batch not found")
    return {"status": "deleted", "batch_id": batch_id}
