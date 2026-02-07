"""File-backed store for batches and results."""

from __future__ import annotations

import json
from typing import Any

import yaml

from app.config import settings

# ── Batches (YAML) ────────────────────────────────────────────────────

def list_batches() -> list[dict]:
    items = []
    for f in sorted(settings.HYPOTHESES_DIR.glob("*.yaml")):
        with open(f) as fh:
            data = yaml.safe_load(fh) or {}
        meta = data.get("metadata", {})
        items.append({
            "batch_id": meta.get("batch_id", f.stem),
            "author": meta.get("author", ""),
            "description": meta.get("description", ""),
            "hypothesis_count": len(data.get("hypotheses", [])),
            "file": f.name,
        })
    return items


def get_batch(batch_id: str) -> dict | None:
    fpath = settings.HYPOTHESES_DIR / f"{batch_id}.yaml"
    if not fpath.exists():
        return None
    with open(fpath) as f:
        return yaml.safe_load(f)


def save_batch(batch_id: str, data: dict) -> str:
    fpath = settings.HYPOTHESES_DIR / f"{batch_id}.yaml"
    with open(fpath, "w") as f:
        yaml.dump(data, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
    return str(fpath)


def delete_batch(batch_id: str) -> bool:
    fpath = settings.HYPOTHESES_DIR / f"{batch_id}.yaml"
    if fpath.exists():
        fpath.unlink()
        return True
    return False


# ── Results (JSON) ────────────────────────────────────────────────────

def list_results() -> list[dict]:
    items = []
    for f in sorted(settings.RESULTS_DIR.glob("*.json"), reverse=True):
        with open(f) as fh:
            data = json.load(fh)
        items.append({
            "batch_id": data.get("batch_id", f.stem),
            "run_timestamp": data.get("run_timestamp", ""),
            "total_hypotheses": data.get("total_hypotheses", 0),
            "summary": data.get("summary", {}),
            "status": data.get("status", "completed"),
        })
    return items


def get_result(batch_id: str) -> dict | None:
    fpath = settings.RESULTS_DIR / f"{batch_id}.json"
    if not fpath.exists():
        return None
    with open(fpath) as f:
        return json.load(f)


def save_result(batch_id: str, data: dict) -> str:
    fpath = settings.RESULTS_DIR / f"{batch_id}.json"
    with open(fpath, "w") as f:
        json.dump(data, f, indent=2, default=str)
    return str(fpath)


# ── Dashboard helpers ─────────────────────────────────────────────────

def get_dashboard_status() -> dict[str, Any]:
    batches = list_batches()
    results = list_results()
    total_hyp = sum(b["hypothesis_count"] for b in batches)

    p = f = i = e = 0
    for r in results:
        s = r.get("summary", {})
        p += s.get("pass", 0)
        f += s.get("fail", 0)
        i += s.get("inconclusive", 0)
        e += s.get("error", 0)

    return {
        "batches_count": len(batches),
        "total_hypotheses": total_hyp,
        "total_tested": p + f + i + e,
        "pass_count": p,
        "fail_count": f,
        "inconclusive_count": i,
        "error_count": e,
        "latest_batch_id": results[0]["batch_id"] if results else None,
    }
