"""API routes for viewing results."""

from fastapi import APIRouter, HTTPException
from app.services import store

router = APIRouter(prefix="/api/results", tags=["Results"])


@router.get("/")
async def list_results():
    items = store.list_results()
    return {"results": items, "total": len(items)}


@router.get("/{batch_id}")
async def get_result(batch_id: str):
    data = store.get_result(batch_id)
    if data is None:
        raise HTTPException(404, "Result not found")
    return data
