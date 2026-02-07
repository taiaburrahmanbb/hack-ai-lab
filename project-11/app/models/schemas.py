"""Pydantic schemas for the Hypothesis Agent."""

from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


# ── Hypothesis spec ───────────────────────────────────────────────────

class HypothesisType(str, Enum):
    COMPARISON = "comparison"
    CORRELATION = "correlation"
    TREND = "trend"
    DISTRIBUTION = "distribution"


class Direction(str, Enum):
    LOWER = "lower"
    HIGHER = "higher"
    DIFFERENT = "different"
    NONE = "none"


class Population(BaseModel):
    target: str
    control: Optional[str] = None


class TimeRange(BaseModel):
    start: date
    end: date


class HypothesisCreate(BaseModel):
    id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    description: str = ""
    type: HypothesisType = HypothesisType.COMPARISON
    population: Optional[Population] = None
    metric: str = ""
    expected_direction: Direction = Direction.DIFFERENT
    significance_level: float = Field(default=0.05, ge=0.001, le=0.1)
    minimum_sample_size: int = Field(default=30, ge=10)
    effect_size_minimum: Optional[float] = None
    tables_hint: list[str] = Field(default_factory=list)
    time_range: Optional[TimeRange] = None
    tags: list[str] = Field(default_factory=list)


class BatchMetadata(BaseModel):
    batch_id: str = ""
    author: str = ""
    created: str = ""
    database: str = ""
    description: str = ""


class HypothesisBatch(BaseModel):
    metadata: BatchMetadata = Field(default_factory=BatchMetadata)
    hypotheses: list[HypothesisCreate] = Field(default_factory=list)


# ── Results ───────────────────────────────────────────────────────────

class Verdict(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    INCONCLUSIVE = "inconclusive"
    ERROR = "error"
    RUNNING = "running"
    QUEUED = "queued"


class HypothesisResult(BaseModel):
    hypothesis_id: str
    title: str = ""
    verdict: Verdict = Verdict.QUEUED
    p_value: Optional[float] = None
    effect_size: Optional[float] = None
    sample_size: Optional[int] = None
    summary: str = ""
    reasoning: str = ""
    queries_executed: list[str] = Field(default_factory=list)
    attempts: int = 0
    completed_at: Optional[str] = None


class BatchResult(BaseModel):
    batch_id: str
    run_timestamp: str
    total_hypotheses: int
    summary: dict[str, int] = Field(default_factory=dict)
    results: list[HypothesisResult] = Field(default_factory=list)
    status: str = "pending"  # pending | running | completed


# ── API request / response ────────────────────────────────────────────

class RunBatchRequest(BaseModel):
    batch_id: str


class RunSingleRequest(BaseModel):
    hypothesis: HypothesisCreate


class SQLQueryRequest(BaseModel):
    query: str


class SQLQueryResponse(BaseModel):
    columns: list[str] = Field(default_factory=list)
    rows: list[dict[str, Any]] = Field(default_factory=list)
    row_count: int = 0
    execution_time_seconds: float = 0.0
    error: Optional[str] = None


class DashboardStatus(BaseModel):
    batches_count: int
    total_hypotheses: int
    total_tested: int
    pass_count: int
    fail_count: int
    inconclusive_count: int
    error_count: int
    latest_batch_id: Optional[str] = None
