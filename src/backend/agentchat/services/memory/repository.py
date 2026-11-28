"""Small synchronous transactions, executed in a thread by async callers.

Conversation and preference rows are locked before deriving ranges or writing.
No model, embedding or vector operation is allowed inside these transactions.
"""
import hashlib
import json
import re
import os
from pathlib import Path
from datetime import datetime, timedelta
from uuid import uuid4

from sqlalchemy import and_, func, or_
from sqlmodel import delete, select, update

from agentchat.database.models.agent import AgentTable
from agentchat.database.models.conversation import ConversationTable
from agentchat.database.models.history import HistoryTable
from agentchat.database.models.memory import (
    ConversationContext, MemoryItem, MemoryJob, MemoryPreference, MemoryRevision,
    ToolResult, utcnow,
)
from agentchat.database.session import session_getter
from agentchat.schemas.memory import MemoryCandidate
from agentchat.services.memory.config import memory_settings


class MemoryConflict(ValueError):
    pass


class MemoryPermission(ValueError):
    pass


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      default=lambda v: v.isoformat() if isinstance(v, datetime) else str(v))


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def contains_secret(value):
    return bool(re.search(
        r"(?i)(?:\b(?:sk|tvly|ghp)[-_][a-z0-9_-]{12,}|-----BEGIN .*PRIVATE KEY|"
        r"(?:password|passwd|api[_ -]?key|secret|密码|密钥|令牌)\s*[:=：]\s*\S+|bearer\s+\S{12,})", str(value)))


class MemoryRepository:
    @classmethod
    def delete_conversation(cls, user_id, cid):
        """Delete source data atomically; extracted memories remain independent."""
        with session_getter() as session:
            cls.preference(session, user_id, lock=True)
            ctx = cls.context(session, user_id, cid, lock=True)
            if any(r.get("status") == "running" and r.get("lease_until", "9999") > utcnow().isoformat()
                   for r in ctx.runs.values()):
                raise MemoryConflict("会话仍在生成，请先停止生成后再删除")
            results = session.exec(select(ToolResult).where(ToolResult.conversation_id == cid)).all()
            # Files stay represented by durable cleanup jobs if filesystem removal fails.
            for result in results:
                if result.content_path:
                    session.add(MemoryJob(user_id=user_id, kind="file_delete",
                        payload={"content_path": result.content_path}))
            for model in (MemoryJob, ToolResult, HistoryTable, ConversationContext, ConversationTable):
                session.exec(delete(model).where(model.conversation_id == cid))
            session.commit()
        return {"conversation_id": cid, "deleted": True, "memories_retained": True}

    @classmethod
    def validate_run(cls, session, user_id, run, memory_id=None):
        """Recheck write authority in the same transaction as the actual mutation."""
        pref = cls.preference(session, user_id, lock=True)
        if (not run.get("write_enabled") or not pref.write_enabled
                or pref.write_epoch != run.get("write_epoch") or pref.scope != run.get("scope")):
            raise MemoryPermission("本轮记忆写入授权已改变")
        cls.authorize(session, user_id, run["conversation_id"])
        agent = session.get(AgentTable, run["agent_id"])
        if (not agent or not agent.enable_memory or not agent.memory_write_enabled
                or agent.memory_write_epoch != run.get("agent_epoch", 0)):
            raise MemoryPermission("智能体记忆写入授权已改变")
        if memory_id:
            if memory_id not in run.get("memory_ids", []):
                raise MemoryPermission("只允许操作本轮已加载的记忆；其他条目请在管理页操作")
            item = session.get(MemoryItem, memory_id)
            local = item and item.scope == "conversation" and item.scope_id == run["conversation_id"]
            if not item or item.user_id != user_id or not (local or (pref.scope == "user" and item.scope == "user")):
                raise MemoryPermission("记忆不在当前授权范围")

    @staticmethod
    def authorize(session, user_id, conversation_id):
        conv = session.get(ConversationTable, conversation_id)
        if not conv or conv.user_id != user_id:
            raise MemoryPermission("无权访问此会话")
        return conv

    @staticmethod
    def preference(session, user_id, lock=False):
        dialect = session.bind.dialect.name
        if dialect == "sqlite":
            from sqlalchemy.dialects.sqlite import insert
            session.exec(insert(MemoryPreference).values(user_id=user_id).on_conflict_do_nothing())
        else:
            from sqlalchemy.dialects.mysql import insert
            session.exec(insert(MemoryPreference).values(user_id=user_id).on_duplicate_key_update(user_id=user_id))
        pref = session.get(MemoryPreference, user_id)
        if lock:
            session.exec(update(MemoryPreference).where(MemoryPreference.user_id == user_id).values(write_epoch=MemoryPreference.write_epoch))
            session.refresh(pref)
        return pref

    @classmethod
    def preferences(cls, user_id, values=None):
        with session_getter() as session:
            pref = cls.preference(session, user_id, lock=True)
            if values is not None:
                if pref.write_enabled and not values["write_enabled"]:
                    pref.write_epoch += 1
                for key in ("read_enabled", "write_enabled", "scope"):
                    setattr(pref, key, values[key])
                session.add(pref)
            session.commit()
            session.refresh(pref)
            return pref.model_dump()

    @classmethod
    def context(cls, session, user_id, cid, lock=False):
        cls.authorize(session, user_id, cid)
        # Serialize initial creation on an already-existing conversation row.
        if lock:
            session.exec(update(ConversationTable).where(ConversationTable.conversation_id == cid).values(
                name=ConversationTable.name, update_time=ConversationTable.update_time))
        ctx = session.get(ConversationContext, cid)
        if ctx is None:
            ctx = ConversationContext(conversation_id=cid, user_id=user_id)
            session.add(ctx)
            session.flush()
        if lock:
            session.exec(update(ConversationContext).where(ConversationContext.conversation_id == cid).values(version=ConversationContext.version))
            session.refresh(ctx)
        return ctx

    @classmethod
    def start_run(cls, user_id, cid, run_id, agent_id):
        with session_getter() as session:
            pref = cls.preference(session, user_id, lock=True)
            ctx = cls.context(session, user_id, cid, lock=True)
            if any(r.get("status") == "running" and r.get("lease_until", "9999") > utcnow().isoformat() for r in ctx.runs.values()):
                raise MemoryConflict("此会话已有正在执行的请求，请先停止或等待完成")
            prior = {key: ({**r, "status": "interrupted"} if r.get("status") == "running" else r)
                     for key, r in list(ctx.runs.items())[-99:]}
            ctx.runs = {**prior, run_id: {"status": "running", "agent_id": agent_id,
                "started_at": utcnow().isoformat(), "lease_until": (utcnow() + timedelta(seconds=180)).isoformat()}}
            ctx.last_activity_at = utcnow()
            ctx.activity_ended = False
            session.add(ctx)
            session.commit()
            return {"scope": pref.scope, "write_epoch": pref.write_epoch,
                    "read_enabled": pref.read_enabled, "write_enabled": pref.write_enabled}

    @classmethod
    def heartbeat_run(cls, user_id, cid, run_id):
        with session_getter() as session:
            ctx = cls.context(session, user_id, cid, lock=True)
            run = ctx.runs.get(run_id)
            if not run or run.get("status") != "running":
                return False
            ctx.runs = {**ctx.runs, run_id: {**run, "lease_until": (utcnow() + timedelta(seconds=180)).isoformat()}}
            ctx.last_activity_at = utcnow()
            session.add(ctx)
            session.commit()
            return True

    @classmethod
    def finish_run(cls, user_id, cid, run_id, status):
        with session_getter() as session:
            ctx = cls.context(session, user_id, cid, lock=True)
            runs = dict(ctx.runs)
            if run_id in runs:
                runs[run_id] = {**runs[run_id], "status": status, "ended_at": utcnow().isoformat()}
            ctx.runs = runs
            ctx.last_activity_at = utcnow()
            session.exec(update(ToolResult).where(ToolResult.run_id == run_id, ToolResult.status == "running").values(
                status="interrupted" if status != "completed" else "error", updated_at=utcnow()))
            session.add(ctx)
            session.commit()

    @classmethod
    def load_context(cls, user_id, cid):
        with session_getter() as session:
            ctx = cls.context(session, user_id, cid, lock=True)
            records = session.exec(select(HistoryTable).where(
                HistoryTable.conversation_id == cid, HistoryTable.seq > ctx.summary_through_seq).order_by(HistoryTable.seq, HistoryTable.create_time, HistoryTable.id)).all()
            turns = {r.turn_id for r in records if r.turn_id}
            results = session.exec(select(ToolResult).where(ToolResult.conversation_id == cid,
                ToolResult.run_id.in_(turns)).order_by(ToolResult.created_at, ToolResult.id)).all() if turns else []
            result = {"context": ctx.model_dump(), "history": [r.model_dump() for r in records],
                      "results": [r.model_dump() for r in results]}
            session.commit()
            return result

    @classmethod
    def queue_extract(cls, session, ctx, end_seq, reason):
        if end_seq <= ctx.memory_through_seq:
            return None
        jobs = session.exec(select(MemoryJob).where(MemoryJob.conversation_id == ctx.conversation_id,
            MemoryJob.kind == "extract", MemoryJob.status.in_(["pending", "running", "failed"])).order_by(MemoryJob.end_seq)).all()
        if any(j.end_seq >= end_seq for j in jobs):
            return jobs[-1].id
        # Pending ranges may extend, but a claimed range never changes.
        pending = next((j for j in reversed(jobs) if j.status == "pending" and j.attempts == 0), None)
        if pending:
            extended = session.exec(update(MemoryJob).where(MemoryJob.id == pending.id,
                MemoryJob.status == "pending", MemoryJob.attempts == 0).values(end_seq=end_seq))
            if extended.rowcount:
                return pending.id
        start = max([ctx.memory_through_seq, *[j.end_seq for j in jobs]]) + 1
        job = MemoryJob(user_id=ctx.user_id, conversation_id=ctx.conversation_id,
                        start_seq=start, end_seq=end_seq, reason=reason)
        session.add(job)
        session.flush()
        return job.id

    @classmethod
    def end_activity(cls, user_id, cid, reason="explicit", now=None, idle_seconds=1200):
        with session_getter() as session:
            ctx = cls.context(session, user_id, cid, lock=True)
            if any(r.get("status") == "running" for r in ctx.runs.values()):
                if reason == "explicit":
                    raise MemoryConflict("当前仍有调用，结束活动段前请先停止生成")
                return None
            if reason == "idle" and (ctx.activity_ended or (now or utcnow()) - ctx.last_activity_at < timedelta(seconds=idle_seconds)):
                return None
            end = session.exec(select(func.max(HistoryTable.seq)).where(HistoryTable.conversation_id == cid)).one() or 0
            job_id = cls.queue_extract(session, ctx, end, reason)
            ctx.activity_ended = True
            session.add(ctx)
            session.commit()
            return job_id

    @classmethod
    def save_snapshot(cls, user_id, cid, expected_version, summary, through_seq, budget):
        with session_getter() as session:
            ctx = cls.context(session, user_id, cid, lock=True)
            if ctx.version != expected_version:
                raise MemoryConflict("上下文版本已更新")
            if through_seq < ctx.summary_through_seq:
                raise MemoryConflict("不能回退摘要边界")
            ctx.summary = summary
            ctx.summary_through_seq = through_seq
            ctx.version += 1
            ctx.last_budget = budget
            cls.queue_extract(session, ctx, through_seq, "compression")
            session.add(ctx)
            session.commit()
            return ctx.version

    @staticmethod
    def identity(user_id, scope, scope_id, candidate):
        base = digest([user_id, scope, scope_id if scope == "conversation" else "", candidate.type,
                       candidate.entity_key.strip().lower(), candidate.subject.strip().lower(),
                       candidate.predicate.strip().lower(), candidate.conditions,
                       candidate.valid_from.isoformat() if candidate.valid_from else None])
        return base, digest([base, candidate.value.strip().casefold()]) if candidate.cardinality == "multiple" else base

    @staticmethod
    def index_job(session, item):
        session.add(MemoryJob(user_id=item.user_id, kind="delete" if item.status in ("deleted", "rejected", "expired") else "index",
                             payload={"memory_id": item.id, "version": item.version}))

    @classmethod
    def apply(cls, session, *, user_id, candidate, scope, cid, source_at, operation_id,
              manual=False, expected_version=None, allow_restore=False, sources=None):
        prior = session.exec(select(MemoryRevision).where(MemoryRevision.operation_id == operation_id)).first()
        if prior:
            return session.get(MemoryItem, prior.memory_id)
        if contains_secret(canonical(candidate.model_dump(mode="json"))):
            raise ValueError("记忆中包含凭据，请移除密码、密钥和令牌")
        if candidate.target_memory_id:
            target = session.get(MemoryItem, candidate.target_memory_id)
            if (not target or target.user_id != user_id or target.scope != scope
                    or (scope == "conversation" and target.scope_id != cid)):
                raise MemoryPermission("记忆更新目标不在当前范围")
            # The model chooses an existing slot, SQL supplies the actual identity.
            # Tombstones remain valid targets so delayed synonym rewrites stay blocked.
            candidate = candidate.model_copy(update={key: getattr(target, key) for key in (
                "entity_key", "subject", "predicate", "conditions", "type", "cardinality", "valid_from")})
        base, identity = cls.identity(user_id, scope, cid, candidate)
        rows = session.exec(select(MemoryItem).where(MemoryItem.user_id == user_id, MemoryItem.base_key == base)).all()
        existing = next((r for r in rows if r.identity_key == identity), None)
        if candidate.cardinality == "single":
            existing = next((r for r in rows if r.status == "active"), existing)
        tombstone = next((r for r in rows if r.status == "deleted" and (
            candidate.cardinality == "single" or r.identity_key == identity)), None)
        if tombstone and not (manual and allow_restore):
            return tombstone
        if existing and expected_version is not None and existing.version != expected_version:
            raise MemoryConflict("记忆已被修改，请刷新后重试")
        status = "active"
        if candidate.type == "procedural" or candidate.source_type in ("uncertain", "legacy"):
            status = "needs_review"
        if existing and not manual and source_at < existing.source_at:
            return existing
        if existing and existing.status == "active" and existing.value != candidate.value:
            if not manual and source_at == existing.source_at:
                return existing
            if not manual and candidate.source_type != "user_explicit":
                status = "needs_review"
        if status == "needs_review" and existing and existing.status == "active":
            identity = base + ":" + digest(operation_id)[:24]
            existing = session.exec(select(MemoryItem).where(MemoryItem.identity_key == identity)).first()
        old_value = existing.value if existing else ""
        source_list = sources or [{"conversation_id": cid, "message_id": ref} for ref in candidate.source_refs]
        if existing:
            # Optimistic write also protects facts updated concurrently in a different conversation.
            version = existing.version
            changed = session.exec(update(MemoryItem).where(MemoryItem.id == existing.id,
                MemoryItem.version == version).values(version=version + 1))
            if changed.rowcount != 1:
                raise MemoryConflict("记忆版本竞争，需要重新处理")
            session.refresh(existing)
            item = existing
            item.sources = list({canonical(s): s for s in [*item.sources, *source_list]}.values())
        else:
            item = MemoryItem(identity_key=identity, base_key=base, user_id=user_id, scope=scope,
                              scope_id=cid if scope == "conversation" else "", type=candidate.type,
                              entity_key=candidate.entity_key, subject=candidate.subject, predicate=candidate.predicate,
                              value=candidate.value, conditions=candidate.conditions, cardinality=candidate.cardinality,
                              sources=source_list)
        item.value = candidate.value
        item.source_at = max(source_at, item.source_at) if existing else source_at
        item.source_type = "manual" if manual else candidate.source_type
        item.status = status
        item.valid_until = candidate.valid_until
        item.valid_from = candidate.valid_from
        item.updated_at = utcnow()
        item.purge_status = "none"
        session.add(item)
        session.flush()
        session.add(MemoryRevision(memory_id=item.id, user_id=user_id, operation_id=operation_id,
            version=item.version, action="update" if old_value else "create", old_value=old_value,
            new_value=item.value, sources=source_list))
        cls.index_job(session, item)
        return item

    @classmethod
    def create(cls, user_id, req, allow_restore=True, authorization=None):
        with session_getter() as session:
            cls.preference(session, user_id, lock=True)
            if authorization is not None:
                cls.validate_run(session, user_id, authorization)
                if req.target_memory_id:
                    cls.validate_run(session, user_id, authorization, req.target_memory_id)
                if req.scope != authorization["scope"] or req.conversation_id != authorization["conversation_id"]:
                    raise MemoryPermission("记忆写入范围不匹配")
            if req.scope == "conversation" or req.conversation_id:
                cls.authorize(session, user_id, req.conversation_id)
            item = cls.apply(session, user_id=user_id,
                candidate=MemoryCandidate(**req.model_dump(exclude={"scope", "conversation_id"})), scope=req.scope,
                cid=req.conversation_id, source_at=utcnow(), operation_id=uuid4().hex,
                manual=True, allow_restore=allow_restore, sources=[{"type": "user_edit", "at": utcnow().isoformat()}])
            session.commit()
            session.refresh(item)
            return item.model_dump()

    @classmethod
    def modify(cls, user_id, memory_id, req, authorization=None):
        with session_getter() as session:
            cls.preference(session, user_id, lock=True)
            if authorization is not None:
                cls.validate_run(session, user_id, authorization, memory_id)
            item = session.get(MemoryItem, memory_id)
            if not item or item.user_id != user_id:
                raise MemoryPermission("记忆不存在或无权访问")
            if item.version != req.expected_version:
                raise MemoryConflict("记忆已被修改，请刷新后重试")
            if item.status == "deleted":
                raise MemoryConflict("此记忆已删除，请通过明确的新建操作重新记住")
            old = item.value
            if req.value is not None:
                if contains_secret(req.value):
                    raise ValueError("记忆中包含凭据")
                item.value = req.value
            if req.action == "delete":
                # Scrub all versions and all competing candidates, retaining only tombstones.
                related_stmt = select(MemoryItem).where(MemoryItem.user_id == user_id, MemoryItem.base_key == item.base_key)
                if item.cardinality == "multiple":
                    related_stmt = related_stmt.where(MemoryItem.id == item.id)
                for related in session.exec(related_stmt).all():
                    legacy_sources = [s for s in related.sources if s.get("legacy_id")]
                    legacy_ids = [s["legacy_id"] for s in legacy_sources]
                    source_ids = [s["message_id"] for s in related.sources if s.get("message_id")]
                    if source_ids:
                        # The original messages remain readable, but cannot later
                        # recreate a forgotten fact under a different predicate.
                        session.exec(update(HistoryTable).where(HistoryTable.id.in_(source_ids)).values(memory_write_enabled=False))
                    related.status = "deleted"
                    related.value = ""
                    related.sources = []
                    related.version += 1
                    related.source_at = utcnow()
                    related.purge_status = "pending"
                    session.add(related)
                    session.exec(update(MemoryRevision).where(MemoryRevision.memory_id == related.id).values(old_value="", new_value="", sources=[]))
                    from agentchat.database.models.memory_history import MemoryHistoryTable
                    if legacy_ids:
                        session.exec(update(MemoryHistoryTable).where(MemoryHistoryTable.memory_id.in_(legacy_ids)).values(
                            old_memory=None, new_memory=None, is_deleted=True))
                    cls.index_job(session, related)
                    for source in legacy_sources:
                        session.add(MemoryJob(user_id=user_id, kind="legacy_delete", payload={
                            "legacy_id": source["legacy_id"], "source": source.get("legacy_source", "")}))
                # Durable extraction payloads are also sensitive copies. Remove matching
                # candidates now; final apply still checks tombstones before any write.
                for job in session.exec(select(MemoryJob).where(MemoryJob.user_id == user_id, MemoryJob.kind == "extract")).all():
                    payload = dict(job.payload)
                    if payload:
                        payload.pop("batches", None)
                        payload["invalidated"] = True
                        job.payload = payload
                        session.add(job)
                old = ""
            else:
                item.version += 1
                item.status = "rejected" if req.action == "reject" else "active"
                item.source_at = utcnow()
                item.source_type = "manual"
                item.sources = [*item.sources, {"type": "user_edit", "at": utcnow().isoformat()}]
                if item.status == "active":
                    # Confirming a competing candidate updates the stable current fact.
                    for other in session.exec(select(MemoryItem).where(MemoryItem.base_key == item.base_key,
                            MemoryItem.id != item.id, MemoryItem.status == "active")).all():
                        if item.cardinality == "single":
                            other.status = "expired"
                            other.version += 1
                            if other.identity_key == item.base_key:
                                other.identity_key = item.base_key + ":arch:" + other.id[:20]
                            session.add(other)
                            cls.index_job(session, other)
                    session.flush()
                    if item.cardinality == "single":
                        item.identity_key = item.base_key
                cls.index_job(session, item)
            item.updated_at = utcnow()
            session.add(item)
            session.add(MemoryRevision(memory_id=item.id, user_id=user_id, operation_id=uuid4().hex,
                version=item.version, action=req.action, old_value=old, new_value=item.value, sources=item.sources))
            session.commit()
            session.refresh(item)
            return item.model_dump()

    @classmethod
    def listing(cls, user_id, offset=0, limit=20, **filters):
        with session_getter() as session:
            stmt = select(MemoryItem).where(MemoryItem.user_id == user_id)
            for key in ("status", "type", "scope", "entity_key"):
                if filters.get(key):
                    stmt = stmt.where(getattr(MemoryItem, key) == filters[key])
            total = session.exec(select(func.count()).select_from(stmt.subquery())).one()
            rows = session.exec(stmt.order_by(MemoryItem.updated_at.desc(), MemoryItem.id).offset(offset).limit(limit)).all()
            return {"items": [r.model_dump() for r in rows], "total": total}

    @classmethod
    def detail(cls, user_id, memory_id):
        with session_getter() as session:
            item = session.get(MemoryItem, memory_id)
            if not item or item.user_id != user_id:
                raise MemoryPermission("记忆不存在或无权访问")
            revisions = session.exec(select(MemoryRevision).where(MemoryRevision.memory_id == memory_id).order_by(MemoryRevision.version, MemoryRevision.created_at)).all()
            return {**item.model_dump(), "history": [r.model_dump() for r in revisions]}

    @classmethod
    def source(cls, user_id, memory_id, message_id):
        with session_getter() as session:
            item = session.get(MemoryItem, memory_id)
            if not item or item.user_id != user_id or item.status == "deleted" or not any(
                    s.get("message_id") == message_id for s in item.sources):
                raise MemoryPermission("来源不存在或无权访问")
            message = session.get(HistoryTable, message_id)
            if not message:
                raise MemoryPermission("原始消息已删除")
            cls.authorize(session, user_id, message.conversation_id)
            return message.model_dump()

    @classmethod
    def eligible_items(cls, user_id, cid, scope, ids=None):
        with session_getter() as session:
            cls.authorize(session, user_id, cid)
            stmt = select(MemoryItem).where(MemoryItem.user_id == user_id, MemoryItem.status == "active",
                or_(MemoryItem.valid_from == None, MemoryItem.valid_from <= utcnow()),
                or_(MemoryItem.valid_until == None, MemoryItem.valid_until > utcnow()))
            local = and_(MemoryItem.scope == "conversation", MemoryItem.scope_id == cid)
            stmt = stmt.where(or_(MemoryItem.scope == "user", local) if scope == "user" else local)
            if ids is not None:
                stmt = stmt.where(MemoryItem.id.in_(ids))
            return [r.model_dump() for r in session.exec(stmt).all()]

    @classmethod
    def tool_event(cls, user_id, cid, run_id, call_id, name, args, content=None, status="running"):
        with session_getter() as session:
            ctx = cls.context(session, user_id, cid, lock=True)
            row = session.exec(select(ToolResult).where(ToolResult.run_id == run_id, ToolResult.tool_call_id == call_id)).first()
            if row is None:
                row = ToolResult(user_id=user_id, conversation_id=cid, run_id=run_id,
                    tool_call_id=call_id, tool_name=name, args=args)
            if content is not None:
                # Private directory is deliberately outside the public uploads mount.
                root = Path(memory_settings().result_path).resolve()
                root.mkdir(parents=True, exist_ok=True)
                path = root / f"{row.id}.txt"
                temporary = root / f"{row.id}.{uuid4().hex}.tmp"
                temporary.write_text(content, encoding="utf-8")
                os.replace(temporary, path)
                row.content_path = str(path)
                row.content = ""
                from agentchat.utils.common import count_tokens_usage
                row.token_count = count_tokens_usage(content)
            row.status = status
            row.updated_at = utcnow()
            ctx.last_activity_at = utcnow()
            session.add(row)
            session.add(ctx)
            session.commit()
            session.refresh(row)
            return row.id

    @classmethod
    def read_result(cls, user_id, result_id, offset=0, limit=8000, keyword=""):
        with session_getter() as session:
            row = session.get(ToolResult, result_id)
            if not row or row.user_id != user_id:
                raise MemoryPermission("工具结果不存在或无权访问")
            content = cls.result_content(row)
            if keyword:
                found = content.casefold().find(keyword.casefold(), offset)
                offset = max(offset, found) if found >= 0 else len(content)
            return {"id": row.id, "status": row.status, "offset": offset,
                    "content": content[offset:offset + limit], "total_chars": len(content),
                    "next_offset": offset + limit if offset + limit < len(content) else None}

    @staticmethod
    def result_content(row):
        if row.content_path:
            path = Path(row.content_path).resolve()
            root = Path(memory_settings().result_path).resolve()
            if not path.is_relative_to(root):
                raise MemoryPermission("无效的私有结果路径")
            return path.read_text(encoding="utf-8")
        return row.content
