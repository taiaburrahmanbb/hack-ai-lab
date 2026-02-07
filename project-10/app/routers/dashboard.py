"""API routes for the dashboard / project status."""

from fastapi import APIRouter

from app.models.schemas import ProjectStatus
from app.services import store

router = APIRouter(prefix="/api/dashboard", tags=["Dashboard"])


@router.get("/status", response_model=ProjectStatus)
async def get_status():
    """Return high-level project status for the dashboard."""
    return store.get_project_status()
