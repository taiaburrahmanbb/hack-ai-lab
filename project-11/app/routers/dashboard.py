"""API route for dashboard status."""

from fastapi import APIRouter
from app.services import store

router = APIRouter(prefix="/api/dashboard", tags=["Dashboard"])


@router.get("/status")
async def get_status():
    return store.get_dashboard_status()
