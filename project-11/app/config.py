"""Application configuration and settings."""

from pathlib import Path
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    APP_TITLE: str = "R&D Hypothesis Agent"
    APP_VERSION: str = "1.0.0"
    APP_DESCRIPTION: str = "Autonomous agent that tests research hypotheses overnight."

    # Paths
    BASE_DIR: Path = Path(__file__).resolve().parent.parent
    DATA_DIR: Path = BASE_DIR / "data"
    HYPOTHESES_DIR: Path = DATA_DIR / "hypotheses"
    RESULTS_DIR: Path = DATA_DIR / "results"

    # LLM / Agent
    ANTHROPIC_API_KEY: str = ""
    LLM_MODEL: str = "claude-sonnet-4-20250514"
    MAX_AGENT_ITERATIONS: int = 15

    # Database
    DATABASE_URL: str = ""

    # Orchestrator
    MAX_PARALLEL_HYPOTHESES: int = 3
    MAX_RETRIES: int = 2

    # SQL Executor
    QUERY_TIMEOUT_SECONDS: int = 30
    ROW_LIMIT: int = 10000

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"


settings = Settings()

settings.HYPOTHESES_DIR.mkdir(parents=True, exist_ok=True)
settings.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
