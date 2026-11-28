from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class MemoryCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["semantic", "episodic", "procedural"] = "semantic"
    entity_key: str = Field(default="user:self", min_length=1, max_length=240)
    subject: str = Field(default="user", min_length=1, max_length=240)
    predicate: str = Field(min_length=1, max_length=160)
    target_memory_id: str = Field(default="", max_length=100, description="纠正或重申已有事实时引用 fact_catalog 的真实 id；新事实留空")
    value: str = Field(min_length=1, max_length=4000)
    conditions: dict[str, str] = Field(default_factory=dict)
    cardinality: Literal["single", "multiple"] = "single"
    source_refs: list[str] = Field(default_factory=list, max_length=30)
    tool_refs: list[str] = Field(default_factory=list, max_length=20)
    evidence_quote: str = Field(default="", max_length=4000)
    source_type: Literal["user_explicit", "verified_result", "uncertain", "manual", "legacy"] = "user_explicit"
    valid_from: datetime | None = None
    valid_until: datetime | None = None


class MemoryBatch(BaseModel):
    candidates: list[MemoryCandidate] = Field(default_factory=list, max_length=50)


class MemoryCreate(MemoryCandidate):
    scope: Literal["user", "conversation"] = "user"
    conversation_id: str = ""


class MemoryUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expected_version: int = Field(ge=1)
    value: str | None = Field(default=None, min_length=1, max_length=4000)
    action: Literal["update", "confirm", "reject", "delete"] = "update"


class MemoryPreferences(BaseModel):
    read_enabled: bool = True
    write_enabled: bool = True
    scope: Literal["user", "conversation"] = "user"
