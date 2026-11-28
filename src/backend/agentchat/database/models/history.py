from datetime import datetime
from typing import List, Literal, Optional
from uuid import uuid4

import pytz
from sqlalchemy import JSON, Column, DateTime, Text, text
from sqlalchemy.dialects.mysql import DATETIME
from sqlmodel import Field, SQLModel

from agentchat.database.models.base import SQLModelSerializable
from agentchat.database.connection import PreciseCurrentTimestamp


# 每条消息
class HistoryTable(SQLModelSerializable, table=True):
    __tablename__ = "history"

    id: str = Field(default_factory=lambda: uuid4().hex, primary_key=True)
    seq: int = Field(default=0, index=True)
    turn_id: str = ""
    agent_id: str = ""
    completion_status: str = "completed"
    memory_write_enabled: bool = False
    memory_scope: str = "user"
    memory_write_epoch: int = 0
    memory_agent_epoch: int = 0
    content: str = Field(sa_column=Column(Text))
    conversation_id: str = Field(description="对话的ID")
    role: str = Literal["assistant", "system", "user"]
    token_usage: int = Field(0, description="当前消息Token 的使用量")
    events: List[dict] = Field(default=[], sa_column=Column(JSON), description="AI回复事件信息 {'type': 'event', 'data': ....}")
    update_time: Optional[datetime] = Field(sa_column=Column(
        DateTime().with_variant(DATETIME(fsp=6), "mysql"),
        nullable=False,
        server_default=PreciseCurrentTimestamp(),
        onupdate=PreciseCurrentTimestamp()
    ),
        description="修改时间"
    )
    create_time: Optional[datetime] = Field(
        sa_column=Column(
            DateTime().with_variant(DATETIME(fsp=6), "mysql"),
            nullable=False,
            server_default=PreciseCurrentTimestamp()
        ),
        description="创建时间"
    )

