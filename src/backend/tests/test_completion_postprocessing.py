"""真实响应结束不等待记忆服务，断开时仍保留已生成的历史。"""
import ast
import asyncio
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import List
from unittest.mock import AsyncMock, Mock
from uuid import uuid4
from contextvars import ContextVar

from fastapi import Depends, HTTPException, Request
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from loguru import logger
from starlette.background import BackgroundTask

from agentchat.api.responses.streaming import WatchedStreamingResponse
from agentchat.protocols.ag_ui import protocol_stream
from agentchat.schemas.completion import CompletionReq


class CompletionPostprocessingTests(unittest.IsolatedAsyncioTestCase):
    async def make_response(self, store_memory):
        class Agent:
            stop_streaming_callback = lambda self: None

            def __init__(self, config):
                pass

            async def init_agent(self):
                pass

            async def astream(self, messages):
                yield {"type": "response_chunk", "data": {"chunk": "回答"}}

        self.history = SimpleNamespace(
            get_short_term_messages=AsyncMock(return_value=[]),
            save_chat_history=AsyncMock(return_value={"first_user": False,"history_id":"h","seq":1}),
        )
        self.conversation = SimpleNamespace(
            resolve_agent=AsyncMock(return_value={"id": "agent", "name": "测试", "system_prompt": "", "enable_memory": True,"memory_read_enabled":True,"memory_write_enabled":True}),
            get_conversation_history_summary=AsyncMock(return_value=""),
            update_conversation_summary=AsyncMock(),
        )
        self.repo = SimpleNamespace(
            start_run=Mock(return_value={"scope":"user","read_enabled":True,"write_enabled":True,"write_epoch":0}),
            load_context=Mock(return_value={"context":{"summary":{}},"history":[]}),
            finish_run=Mock(),heartbeat_run=Mock(return_value=True),
        )
        ns = dict(globals(), MemoryRepository=self.repo, MemoryConflict=ValueError,
                  memory_run=ContextVar("test_run",default=None),canonical=json.dumps,
                  memory_index=SimpleNamespace(search=AsyncMock(return_value=[])), ConversationService=self.conversation, HistoryService=self.history,
                  AgentConfig=lambda **values: SimpleNamespace(**values), GeneralAgent=Agent,
                  UserPayload=SimpleNamespace, get_login_user=lambda: None, memory_client=object(),
                  search_optional_memory=AsyncMock(return_value=("", True)), store_optional_memory=store_memory,
                  SYSTEM_PROMPT="test", attachment_events=lambda req: [], count_tokens_usage=lambda text: 1,
                  build_completion_user_input=lambda **values: values["user_input"],
                  build_completion_system_prompt=lambda *args: "test")
        for name in ("set_user_id_context", "set_agent_name_context", "set_conversation_id_context", "bind_log_context"):
            ns[name] = lambda *args, **kwargs: None
        path = Path(__file__).resolve().parents[1] / "agentchat/api/v1/completion.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        tree.body = [node for node in tree.body if getattr(node, "name", None) == "completion"]
        tree.body[0].decorator_list = []
        exec(compile(tree, str(path), "exec"), ns)
        return await ns["completion"](
            req=CompletionReq(conversation_id="conversation", user_input="问题"),
            login_user=SimpleNamespace(user_id="user"),
            request=SimpleNamespace(headers={"x-agentchat-protocol": "ag-ui/1.0"}),
        )

    async def test_http_finishes_without_per_turn_memory_extraction(self):
        memory = AsyncMock()
        response = await self.make_response(memory)
        frames = []
        async def send(message):
            if message["type"] == "http.response.body":
                frames.append(message.get("body", b""))
        async def receive():
            await asyncio.Event().wait()
        await asyncio.wait_for(response({"type":"http","asgi":{"spec_version":"2.4"}},receive,send),2)
        self.assertIn(b"RUN_FINISHED", b"".join(frames))
        self.assertEqual(self.history.save_chat_history.await_count,2)
        self.assertEqual(self.history.save_chat_history.call_args.kwargs["completion_status"],"completed")
        memory.assert_not_awaited()
        self.conversation.update_conversation_summary.assert_not_awaited()
        self.assertEqual(self.repo.finish_run.call_args.args[-1],"completed")

    async def test_cancelled_stream_keeps_history_without_postprocessing(self):
        memory = AsyncMock()
        response = await self.make_response(memory)
        while "TEXT_MESSAGE_CONTENT" not in await anext(response.body_iterator):
            pass
        await response.body_iterator.aclose()
        self.assertIsNone(response.background)
        self.assertEqual(self.history.save_chat_history.call_args.kwargs["content"], "回答")
        memory.assert_not_awaited()
        self.conversation.update_conversation_summary.assert_not_awaited()
