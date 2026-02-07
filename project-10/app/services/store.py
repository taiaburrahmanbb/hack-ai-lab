"""Simple in-memory + file-backed store for taxonomies, generations, and models.

For the hackathon we keep things lightweight — data lives in memory and is
persisted as JSON/YAML files under data/ and trained_models/.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from app.config import settings
from app.services.classifier import DistilledClassifier

# ── In-memory registries ──────────────────────────────────────────────

_taxonomies: dict[str, dict[str, Any]] = {}
_generations: dict[str, dict[str, Any]] = {}
_models: dict[str, dict[str, Any]] = {}


# ── Taxonomy ──────────────────────────────────────────────────────────

def save_taxonomy(name: str, description: str, categories: list[dict]) -> dict:
    tid = uuid.uuid4().hex[:10]
    entry = {
        "id": tid,
        "name": name,
        "description": description,
        "categories": categories,
        "created_at": datetime.utcnow().isoformat(),
        "category_count": len(categories),
    }
    _taxonomies[tid] = entry

    # Persist to YAML
    fpath = settings.TAXONOMY_DIR / f"{tid}.yaml"
    with open(fpath, "w") as f:
        yaml.dump(entry, f, default_flow_style=False, allow_unicode=True)

    return entry


def get_taxonomy(tid: str) -> dict | None:
    if tid in _taxonomies:
        return _taxonomies[tid]
    # Try loading from disk
    fpath = settings.TAXONOMY_DIR / f"{tid}.yaml"
    if fpath.exists():
        with open(fpath) as f:
            data = yaml.safe_load(f)
        _taxonomies[tid] = data
        return data
    return None


def list_taxonomies() -> list[dict]:
    # Load any files not yet in memory
    for fpath in settings.TAXONOMY_DIR.glob("*.yaml"):
        tid = fpath.stem
        if tid not in _taxonomies:
            with open(fpath) as f:
                _taxonomies[tid] = yaml.safe_load(f)
    return list(_taxonomies.values())


def delete_taxonomy(tid: str) -> bool:
    if tid in _taxonomies:
        del _taxonomies[tid]
    fpath = settings.TAXONOMY_DIR / f"{tid}.yaml"
    if fpath.exists():
        fpath.unlink()
        return True
    return False


# ── Generations ───────────────────────────────────────────────────────

def save_generation(
    taxonomy_id: str,
    taxonomy_name: str,
    data: dict[str, list[str]],
) -> dict:
    gid = uuid.uuid4().hex[:10]
    categories = [
        {"category_name": cat, "examples": exs, "count": len(exs)}
        for cat, exs in data.items()
    ]
    entry = {
        "generation_id": gid,
        "taxonomy_id": taxonomy_id,
        "taxonomy_name": taxonomy_name,
        "total_examples": sum(len(v) for v in data.values()),
        "categories": categories,
        "generated_at": datetime.utcnow().isoformat(),
    }
    _generations[gid] = entry

    # Persist
    fpath = settings.DATA_DIR / "generations" / f"{gid}.json"
    fpath.parent.mkdir(parents=True, exist_ok=True)
    with open(fpath, "w") as f:
        json.dump(entry, f, indent=2)

    return entry


def get_generation(gid: str) -> dict | None:
    if gid in _generations:
        return _generations[gid]
    fpath = settings.DATA_DIR / "generations" / f"{gid}.json"
    if fpath.exists():
        with open(fpath) as f:
            data = json.load(f)
        _generations[gid] = data
        return data
    return None


def get_generation_labeled_data(gid: str) -> dict[str, list[str]] | None:
    gen = get_generation(gid)
    if gen is None:
        return None
    return {cat["category_name"]: cat["examples"] for cat in gen["categories"]}


def list_generations() -> list[dict]:
    gen_dir = settings.DATA_DIR / "generations"
    if gen_dir.exists():
        for fpath in gen_dir.glob("*.json"):
            gid = fpath.stem
            if gid not in _generations:
                with open(fpath) as f:
                    _generations[gid] = json.load(f)
    return list(_generations.values())


# ── Models ────────────────────────────────────────────────────────────

def save_model(
    model: DistilledClassifier,
    model_name: str,
    generation_id: str,
    taxonomy_id: str,
    metrics: dict,
) -> dict:
    mid = uuid.uuid4().hex[:10]
    model_path = settings.MODELS_DIR / f"{mid}.joblib"
    model.save(model_path)

    entry = {
        "model_id": mid,
        "model_name": model_name,
        "generation_id": generation_id,
        "taxonomy_id": taxonomy_id,
        "metrics": metrics,
        "trained_at": datetime.utcnow().isoformat(),
        "path": str(model_path),
    }
    _models[mid] = entry

    # Persist metadata
    meta_path = settings.MODELS_DIR / f"{mid}_meta.json"
    with open(meta_path, "w") as f:
        json.dump(entry, f, indent=2)

    return entry


def get_model(mid: str) -> dict | None:
    if mid in _models:
        return _models[mid]
    meta_path = settings.MODELS_DIR / f"{mid}_meta.json"
    if meta_path.exists():
        with open(meta_path) as f:
            data = json.load(f)
        _models[mid] = data
        return data
    return None


def load_classifier(mid: str) -> DistilledClassifier | None:
    meta = get_model(mid)
    if meta is None:
        return None
    model_path = Path(meta["path"])
    if not model_path.exists():
        return None
    return DistilledClassifier.load(model_path)


def list_models() -> list[dict]:
    for fpath in settings.MODELS_DIR.glob("*_meta.json"):
        mid = fpath.stem.replace("_meta", "")
        if mid not in _models:
            with open(fpath) as f:
                _models[mid] = json.load(f)
    return list(_models.values())


# ── Dashboard helpers ─────────────────────────────────────────────────

def get_project_status() -> dict:
    taxonomies = list_taxonomies()
    generations = list_generations()
    models = list_models()

    latest_acc = None
    if models:
        latest = max(models, key=lambda m: m.get("trained_at", ""))
        latest_acc = latest.get("metrics", {}).get("test_accuracy")

    return {
        "taxonomies_count": len(taxonomies),
        "generations_count": len(generations),
        "models_count": len(models),
        "latest_accuracy": latest_acc,
    }
