"""Batch orchestrator — runs multiple hypotheses with parallelism and retries."""

from __future__ import annotations

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

from app.config import settings
from app.services.agent import HypothesisAgent
from app.services.executor import SQLExecutor


class BatchOrchestrator:
    """Manages batch hypothesis execution with progress tracking."""

    def __init__(
        self,
        executor: SQLExecutor | None = None,
        max_parallel: int | None = None,
        max_retries: int | None = None,
    ):
        self.executor = executor or SQLExecutor()
        self.agent = HypothesisAgent(self.executor)
        self.max_parallel = max_parallel or settings.MAX_PARALLEL_HYPOTHESES
        self.max_retries = max_retries or settings.MAX_RETRIES
        self.progress: dict[str, str] = {}
        self.results: list[dict] = []

    async def run_batch(self, hypotheses: list[dict[str, Any]]) -> list[dict]:
        """Run a batch of hypotheses with parallel execution."""
        self.progress = {h["id"]: "queued" for h in hypotheses}
        self.results = []

        sem = asyncio.Semaphore(self.max_parallel)
        loop = asyncio.get_event_loop()
        pool = ThreadPoolExecutor(max_workers=self.max_parallel)

        async def _run_one(h: dict) -> dict:
            async with sem:
                self.progress[h["id"]] = "running"

                for attempt in range(self.max_retries + 1):
                    try:
                        result = await loop.run_in_executor(
                            pool, self.agent.test_hypothesis, h,
                        )
                        result["title"] = h.get("title", "")
                        result["attempts"] = attempt + 1
                        result["completed_at"] = datetime.utcnow().isoformat()
                        self.progress[h["id"]] = result.get("verdict", "error")
                        return result
                    except Exception as exc:
                        if attempt == self.max_retries:
                            err = {
                                "hypothesis_id": h["id"],
                                "title": h.get("title", ""),
                                "verdict": "error",
                                "summary": f"Failed after {self.max_retries + 1} attempts.",
                                "reasoning": str(exc),
                                "attempts": attempt + 1,
                                "completed_at": datetime.utcnow().isoformat(),
                            }
                            self.progress[h["id"]] = "error"
                            return err
                        await asyncio.sleep(2 ** attempt)
            # Should not reach here
            return {"hypothesis_id": h["id"], "verdict": "error", "summary": "Unexpected error"}

        tasks = [_run_one(h) for h in hypotheses]
        self.results = await asyncio.gather(*tasks)
        return self.results

    def get_progress(self) -> dict[str, str]:
        return dict(self.progress)

    def build_batch_result(self, batch_id: str) -> dict:
        """Build a structured batch result object."""
        return {
            "batch_id": batch_id,
            "run_timestamp": datetime.utcnow().isoformat(),
            "total_hypotheses": len(self.results),
            "summary": {
                "pass": sum(1 for r in self.results if r.get("verdict") == "pass"),
                "fail": sum(1 for r in self.results if r.get("verdict") == "fail"),
                "inconclusive": sum(1 for r in self.results if r.get("verdict") == "inconclusive"),
                "error": sum(1 for r in self.results if r.get("verdict") == "error"),
            },
            "results": self.results,
            "status": "completed",
        }

    def save_results(self, batch_id: str) -> str:
        """Save results to JSON file. Returns the file path."""
        data = self.build_batch_result(batch_id)
        out_path = settings.RESULTS_DIR / f"{batch_id}.json"
        with open(out_path, "w") as f:
            json.dump(data, f, indent=2, default=str)
        return str(out_path)
