"""Knowledge Distillation Framework – FastAPI Application."""

from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pathlib import Path

from app.config import settings
from app.routers import (
    taxonomy,
    generation,
    training,
    prediction,
    evaluation,
    clustering,
    dashboard,
)

app = FastAPI(
    title=settings.APP_TITLE,
    version=settings.APP_VERSION,
    description=settings.APP_DESCRIPTION,
)

# ── Static files & templates ──────────────────────────────────────────

STATIC_DIR = Path(__file__).parent / "static"
TEMPLATES_DIR = Path(__file__).parent / "templates"

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

# ── Register API routers ──────────────────────────────────────────────

app.include_router(taxonomy.router)
app.include_router(generation.router)
app.include_router(training.router)
app.include_router(prediction.router)
app.include_router(evaluation.router)
app.include_router(clustering.router)
app.include_router(dashboard.router)

# ── Web UI route ──────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
async def index(request: Request):
    """Serve the main dashboard page."""
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/health")
async def health_check():
    """Simple health check endpoint."""
    return {"status": "ok", "app": settings.APP_TITLE, "version": settings.APP_VERSION}
