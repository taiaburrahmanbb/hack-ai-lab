"""API routes for LLM-based example generation."""

from fastapi import APIRouter, HTTPException

from app.models.schemas import GenerationRequest, GenerationResult
from app.services import store
from app.services.generator import generate_examples_for_taxonomy

router = APIRouter(prefix="/api/generation", tags=["Generation"])


@router.post("/", response_model=GenerationResult)
async def generate_examples(payload: GenerationRequest):
    """Generate synthetic examples for all categories in a taxonomy."""
    taxonomy = store.get_taxonomy(payload.taxonomy_id)
    if taxonomy is None:
        raise HTTPException(status_code=404, detail="Taxonomy not found")

    categories = taxonomy["categories"]
    labeled_data = await generate_examples_for_taxonomy(
        categories,
        n_per_category=payload.examples_per_category,
        temperature=payload.temperature,
        diverse=payload.diversity_prompt,
    )

    entry = store.save_generation(
        taxonomy_id=taxonomy["id"],
        taxonomy_name=taxonomy["name"],
        data=labeled_data,
    )

    return {
        "taxonomy_id": entry["taxonomy_id"],
        "taxonomy_name": entry["taxonomy_name"],
        "total_examples": entry["total_examples"],
        "categories": entry["categories"],
        "generated_at": entry["generated_at"],
        "generation_id": entry["generation_id"],
    }


@router.get("/")
async def list_generations():
    """List all generation runs."""
    items = store.list_generations()
    return {"generations": items, "total": len(items)}


@router.get("/{generation_id}")
async def get_generation(generation_id: str):
    """Retrieve a specific generation by ID."""
    entry = store.get_generation(generation_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="Generation not found")
    return entry
