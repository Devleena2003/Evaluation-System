from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from functools import lru_cache

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    rag_engine_base_url: str = Field(default="http://127.0.0.1:8000")
    agent_base_url: str = Field(default="http://127.0.0.1:8001")
    benchmark_dataset_path: str = Field(default="datasets/benchmark_v1.json")
    reports_dir: str = Field(default="reports")
    eval_top_k: int = Field(default=5, ge=1, le=20)
    request_timeout_seconds: float = Field(default=90.0, ge=1.0, le=300.0)
    llm_base_url: str = Field(default="https://api.groq.com/openai/v1")
    llm_api_key: str = Field(default="")
    llm_model: str = Field(default="openai/gpt-oss-20b")
    judge_pace_seconds: float = Field(default=1.5, ge=0.0, le=10.0)
    # OpenTelemetry (set to http://127.0.0.1:6006/v1/traces when Phoenix is running)
    otel_service_name: str = Field(default="ai-eval-observability")
    otel_exporter_otlp_endpoint: str = Field(default="")

@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()