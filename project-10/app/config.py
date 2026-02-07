"""Application configuration and settings."""

import os
from pathlib import Path
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Global application settings loaded from environment or .env file."""

    APP_TITLE: str = "Knowledge Distillation Framework"
    APP_VERSION: str = "1.0.0"
    APP_DESCRIPTION: str = "Train classifiers with minimal ground truth data using LLM-generated examples."

    # Paths
    BASE_DIR: Path = Path(__file__).resolve().parent.parent
    DATA_DIR: Path = BASE_DIR / "data"
    TAXONOMY_DIR: Path = DATA_DIR / "taxonomies"
    MODELS_DIR: Path = BASE_DIR / "trained_models"

    # Embedding model
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    EMBEDDING_DIMENSION: int = 384

    # LLM settings
    ANTHROPIC_API_KEY: str = ""
    LLM_MODEL: str = "claude-sonnet-4-20250514"
    LLM_MAX_TOKENS: int = 4096
    DEFAULT_EXAMPLES_PER_CATEGORY: int = 50

    # Classifier settings
    CLASSIFIER_MAX_ITER: int = 1000
    CLASSIFIER_C: float = 1.0
    TEST_SPLIT: float = 0.2

    # Clustering
    MIN_CLUSTER_SIZE: int = 10
    UMAP_COMPONENTS: int = 2

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"


settings = Settings()

# Ensure directories exist
settings.TAXONOMY_DIR.mkdir(parents=True, exist_ok=True)
settings.MODELS_DIR.mkdir(parents=True, exist_ok=True)
