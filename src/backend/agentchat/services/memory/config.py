from pydantic import BaseModel, Field, model_validator

from agentchat.settings import app_settings


class MemoryItem(BaseModel):
    """Legacy optional-memory response retained for Mars callers."""
    id: str
    memory: str
    hash: str | None = None
    metadata: dict | None = None
    score: float | None = None
    created_at: str | None = None
    updated_at: str | None = None


class MemorySettings(BaseModel):
    enabled: bool = True
    idle_seconds: int = Field(default=1200, ge=1)
    scan_seconds: int = Field(default=60, ge=1)
    lease_seconds: int = Field(default=600, ge=10)
    max_attempts: int = Field(default=3, ge=1)
    batch_tokens: int = Field(default=16000, ge=100)
    retrieval_candidates: int = Field(default=20, ge=1, le=20)
    injection_items: int = Field(default=8, ge=1, le=8)
    injection_tokens: int = Field(default=4000, ge=100, le=4000)
    vector_path: str = "data/memory_index"
    collection: str = "agentchat_memory_v2"
    result_path: str = "data/private_results"
    max_distance: float = Field(default=.7, ge=0, le=2)
    relevance_check: bool = True
    relevance_timeout: int = Field(default=12, ge=1, le=60)
    # Only explicitly imported legacy collections may be purged by the worker.
    legacy_sources: dict[str, dict[str, str]] = Field(default_factory=dict)


class ContextSettings(BaseModel):
    context_window: int = Field(default=256000, ge=1000)
    input_limit: int = Field(default=200000, ge=1000)
    output_tokens: int = Field(default=8192, ge=1, le=56000)
    safety_tokens: int = Field(default=8000, ge=0)
    trigger_ratio: float = Field(default=.8, gt=0, lt=1)
    target_ratio: float = Field(default=.4, gt=0, lt=1)
    summary_tokens: int = Field(default=6000, ge=100, le=8000)
    tool_tokens: int = Field(default=8000, ge=100, le=8000)

    @model_validator(mode="after")
    def validate_ratios(self):
        if self.target_ratio >= self.trigger_ratio:
            raise ValueError("context.target_ratio 必须小于 trigger_ratio")
        return self


def memory_settings():
    return MemorySettings(**app_settings.memory)


def context_settings():
    return ContextSettings(**app_settings.context)
