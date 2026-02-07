"""Pydantic schemas for request/response models."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


# ── Taxonomy ──────────────────────────────────────────────────────────

class CategoryBase(BaseModel):
    name: str = Field(..., min_length=1, max_length=120, examples=["Economic Anxiety"])
    description: str = Field(default="", examples=["Concerns about personal or national economic conditions"])
    keywords: list[str] = Field(default_factory=list, examples=[["inflation", "recession"]])
    parent: Optional[str] = Field(default=None, examples=["Financial Narratives"])


class CategoryCreate(CategoryBase):
    pass


class Category(CategoryBase):
    id: int


class TaxonomyCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=200, examples=["Narrative Taxonomy v1"])
    description: str = Field(default="")
    categories: list[CategoryCreate] = Field(default_factory=list)


class Taxonomy(BaseModel):
    id: str
    name: str
    description: str
    categories: list[CategoryCreate]
    created_at: str
    category_count: int


class TaxonomyList(BaseModel):
    taxonomies: list[Taxonomy]
    total: int


# ── Example Generation ────────────────────────────────────────────────

class GenerationRequest(BaseModel):
    taxonomy_id: str
    examples_per_category: int = Field(default=50, ge=5, le=500)
    temperature: float = Field(default=0.8, ge=0.0, le=1.5)
    diversity_prompt: bool = Field(default=True)


class GeneratedExamples(BaseModel):
    taxonomy_id: str
    category_name: str
    examples: list[str]
    count: int


class GenerationResult(BaseModel):
    taxonomy_id: str
    taxonomy_name: str
    total_examples: int
    categories: list[GeneratedExamples]
    generated_at: str
    generation_id: str


# ── Training ──────────────────────────────────────────────────────────

class TrainingRequest(BaseModel):
    generation_id: str
    test_split: float = Field(default=0.2, ge=0.05, le=0.5)
    model_name: Optional[str] = Field(default=None, examples=["narrative_classifier_v1"])


class TrainingMetrics(BaseModel):
    train_accuracy: float
    test_accuracy: float
    n_train: int
    n_test: int
    n_classes: int
    per_class: dict[str, dict[str, float]]  # {class: {precision, recall, f1}}
    confusion_matrix: list[list[int]]
    class_labels: list[str]


class TrainingResult(BaseModel):
    model_id: str
    model_name: str
    generation_id: str
    taxonomy_id: str
    metrics: TrainingMetrics
    trained_at: str


# ── Prediction ────────────────────────────────────────────────────────

class PredictionRequest(BaseModel):
    model_id: str
    texts: list[str] = Field(..., min_length=1)


class SinglePrediction(BaseModel):
    text: str
    predicted_category: str
    confidence: float
    all_scores: dict[str, float]


class PredictionResult(BaseModel):
    model_id: str
    predictions: list[SinglePrediction]
    count: int


# ── Evaluation ────────────────────────────────────────────────────────

class EvaluationRequest(BaseModel):
    model_id: str
    generation_id: str


class EvaluationResult(BaseModel):
    model_id: str
    accuracy: float
    classification_report: dict
    confusion_matrix: list[list[int]]
    class_labels: list[str]
    n_samples: int
    evaluated_at: str


# ── Clustering ────────────────────────────────────────────────────────

class ClusterRequest(BaseModel):
    texts: list[str] = Field(..., min_length=10)
    n_clusters: Optional[int] = Field(default=None, ge=2, le=100)


class ClusterInfo(BaseModel):
    cluster_id: int
    size: int
    sample_texts: list[str]


class ClusterResult(BaseModel):
    n_clusters: int
    clusters: list[ClusterInfo]
    total_texts: int


# ── Dashboard / Status ────────────────────────────────────────────────

class ProjectStatus(BaseModel):
    taxonomies_count: int
    generations_count: int
    models_count: int
    latest_accuracy: Optional[float]
