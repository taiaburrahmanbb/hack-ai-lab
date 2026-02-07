"""API routes for taxonomy management."""

from fastapi import APIRouter, HTTPException

from app.models.schemas import TaxonomyCreate, Taxonomy, TaxonomyList
from app.services import store

router = APIRouter(prefix="/api/taxonomy", tags=["Taxonomy"])


@router.post("/", response_model=Taxonomy, status_code=201)
async def create_taxonomy(payload: TaxonomyCreate):
    """Create a new taxonomy with categories."""
    categories = [cat.model_dump() for cat in payload.categories]
    entry = store.save_taxonomy(payload.name, payload.description, categories)
    return entry


@router.get("/", response_model=TaxonomyList)
async def list_taxonomies():
    """List all saved taxonomies."""
    items = store.list_taxonomies()
    return {"taxonomies": items, "total": len(items)}


@router.get("/{taxonomy_id}", response_model=Taxonomy)
async def get_taxonomy(taxonomy_id: str):
    """Retrieve a single taxonomy by ID."""
    entry = store.get_taxonomy(taxonomy_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="Taxonomy not found")
    return entry


@router.delete("/{taxonomy_id}")
async def delete_taxonomy(taxonomy_id: str):
    """Delete a taxonomy."""
    deleted = store.delete_taxonomy(taxonomy_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Taxonomy not found")
    return {"status": "deleted", "id": taxonomy_id}
