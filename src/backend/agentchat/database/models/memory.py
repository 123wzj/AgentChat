"""SQL is authoritative; vector entries are disposable, versioned indexes."""
from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import JSON, Column, Text, UniqueConstraint, DateTime
from sqlalchemy.dialects.mysql import DATETIME
from sqlmodel import Field, SQLModel


def utcnow():
    return datetime.now(timezone.utc).replace(tzinfo=None)


def precise_time(nullable=False):
    return Column(DateTime().with_variant(DATETIME(fsp=6), "mysql"), nullable=nullable)


class ConversationContext(SQLModel, table=True):
    __tablename__ = "conversation_context"
    conversation_id: str = Field(primary_key=True)
    user_id: str = Field(index=True)
    version: int = 0
    summary: dict = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))
    summary_through_seq: int = 0
    memory_through_seq: int = 0
    last_activity_at: datetime = Field(default_factory=utcnow, sa_column=Column(DateTime().with_variant(DATETIME(fsp=6), "mysql"), nullable=False, index=True))
    runs: dict = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))
    activity_ended: bool = False
    last_budget: dict = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))


class MemoryPreference(SQLModel, table=True):
    __tablename__ = "memory_preference"
    user_id: str = Field(primary_key=True)
    read_enabled: bool = True
    write_enabled: bool = True
    scope: str = "user"
    # Every disable invalidates work already prepared in another process.
    write_epoch: int = 0


class MemoryItem(SQLModel, table=True):
    __tablename__ = "memory_item"
    id: str = Field(default_factory=lambda: uuid4().hex, primary_key=True)
    identity_key: str = Field(unique=True, max_length=100)
    base_key: str = Field(index=True, max_length=64)
    user_id: str = Field(index=True)
    scope: str = "user"
    scope_id: str = ""
    type: str = "semantic"
    entity_key: str = "user:self"
    subject: str = "user"
    predicate: str
    value: str = Field(sa_column=Column(Text, nullable=False))
    conditions: dict = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))
    cardinality: str = "single"
    status: str = Field(default="active", index=True)
    version: int = 1
    source_at: datetime = Field(default_factory=utcnow, sa_column=precise_time())
    source_type: str = "manual"
    valid_from: datetime | None = None
    sources: list = Field(default_factory=list, sa_column=Column(JSON, nullable=False))
    valid_until: datetime | None = None
    updated_at: datetime = Field(default_factory=utcnow, sa_column=precise_time())
    index_version: int = 0
    purge_status: str = "none"


class MemoryRevision(SQLModel, table=True):
    __tablename__ = "memory_revision"
    id: str = Field(default_factory=lambda: uuid4().hex, primary_key=True)
    memory_id: str = Field(index=True)
    user_id: str = Field(index=True)
    operation_id: str = Field(unique=True, max_length=150)
    version: int
    action: str
    old_value: str = Field(default="", sa_column=Column(Text, nullable=False))
    new_value: str = Field(default="", sa_column=Column(Text, nullable=False))
    sources: list = Field(default_factory=list, sa_column=Column(JSON, nullable=False))
    created_at: datetime = Field(default_factory=utcnow, sa_column=precise_time())


class MemoryJob(SQLModel, table=True):
    __tablename__ = "memory_job"
    id: str = Field(default_factory=lambda: uuid4().hex, primary_key=True)
    user_id: str = Field(index=True)
    conversation_id: str = Field(default="", index=True)
    kind: str = "extract"
    reason: str = "idle"
    start_seq: int = 0
    end_seq: int = 0
    status: str = Field(default="pending", index=True)
    attempts: int = 0
    lease_token: str = ""
    lease_until: datetime | None = Field(default=None, sa_column=precise_time(True))
    available_at: datetime = Field(default_factory=utcnow, sa_column=precise_time())
    payload: dict = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))
    error: str = ""
    created_at: datetime = Field(default_factory=utcnow, sa_column=precise_time())
    updated_at: datetime = Field(default_factory=utcnow, sa_column=precise_time())


class ToolResult(SQLModel, table=True):
    __tablename__ = "tool_result"
    __table_args__ = (UniqueConstraint("run_id", "tool_call_id", name="uq_tool_result_run_call"),)
    id: str = Field(default_factory=lambda: uuid4().hex, primary_key=True)
    user_id: str = Field(index=True)
    conversation_id: str = Field(index=True)
    run_id: str = Field(index=True)
    tool_call_id: str
    tool_name: str
    args: dict = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))
    content: str = Field(default="", sa_column=Column(Text, nullable=False))
    content_path: str = ""
    token_count: int = 0
    status: str = "running"
    created_at: datetime = Field(default_factory=utcnow, sa_column=precise_time())
    updated_at: datetime = Field(default_factory=utcnow, sa_column=precise_time())
