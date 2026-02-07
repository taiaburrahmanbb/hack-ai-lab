"""API routes for running hypothesis tests."""

from fastapi import APIRouter, HTTPException
from app.models.schemas import RunBatchRequest, RunSingleRequest
from app.services import store
from app.services.orchestrator import BatchOrchestrator
from app.services.executor import SQLExecutor
from app.services.agent import HypothesisAgent

router = APIRouter(prefix="/api/run", tags=["Runner"])

# Module-level orchestrator so progress can be queried
_orchestrator: BatchOrchestrator | None = None


@router.post("/batch")
async def run_batch(payload: RunBatchRequest):
    """Run all hypotheses in a batch."""
    global _orchestrator

    batch_data = store.get_batch(payload.batch_id)
    if batch_data is None:
        raise HTTPException(404, "Batch not found")

    hypotheses = batch_data.get("hypotheses", [])
    if not hypotheses:
        raise HTTPException(400, "Batch has no hypotheses")

    _orchestrator = BatchOrchestrator()
    results = await _orchestrator.run_batch(hypotheses)
    batch_result = _orchestrator.build_batch_result(payload.batch_id)
    store.save_result(payload.batch_id, batch_result)

    return batch_result


@router.post("/single")
async def run_single(payload: RunSingleRequest):
    """Run a single hypothesis (not from a batch)."""
    executor = SQLExecutor()
    agent = HypothesisAgent(executor)
    h = payload.hypothesis.model_dump(mode="json")
    result = agent.test_hypothesis(h)
    result["title"] = h.get("title", "")
    return result


@router.get("/progress")
async def get_progress():
    """Get current batch execution progress."""
    if _orchestrator is None:
        return {"progress": {}, "running": False}
    return {"progress": _orchestrator.get_progress(), "running": True}
