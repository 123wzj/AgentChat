"""Explicit, idempotent legacy import. Never trusts a vector's claimed owner alone."""
from datetime import timedelta

from sqlmodel import select

from agentchat.database.models.conversation import ConversationTable
from agentchat.database.models.history import HistoryTable
from agentchat.database.models.memory import MemoryJob, utcnow
from agentchat.database.session import session_getter
from agentchat.schemas.memory import MemoryCandidate
from agentchat.services.memory.repository import MemoryRepository, contains_secret, digest


def import_legacy(collection, *, source_name, page_size=100):
    counts = {"imported": 0, "quarantined": 0, "skipped": 0}
    offset = 0
    while True:
        page = collection.get(limit=page_size, offset=offset, include=["metadatas", "documents"])
        if not page["ids"]:
            return counts
        for index, legacy_id in enumerate(page["ids"]):
            meta = (page.get("metadatas") or [])[index] or {}
            body = str(meta.get("data") or (page.get("documents") or [None] * len(page["ids"]))[index] or "")
            operation_id = "legacy:" + digest([source_name, legacy_id])
            with session_getter() as session:
                marker = session.exec(select(MemoryJob).where(MemoryJob.id == operation_id)).first()
                if marker:
                    counts["skipped"] += 1
                    continue
                cid = str(meta.get("run_id") or meta.get("conversation_id") or "")
                conversation = session.get(ConversationTable, cid)
                safe = conversation and (not meta.get("user_id") or str(meta["user_id"]) == conversation.user_id)
                if not safe or not body.strip() or len(body) > 4000 or contains_secret(body):
                    # Quarantine contains identifiers/reason only, never unowned plaintext.
                    session.add(MemoryJob(id=operation_id, user_id="__legacy_quarantine__", kind="legacy_review",
                        status="completed", payload={"legacy_id": legacy_id, "source": source_name,
                        "reason": "owner_or_content_unverified"}))
                    counts["quarantined"] += 1
                else:
                    MemoryRepository.preference(session, conversation.user_id, lock=True)
                    source = session.get(HistoryTable, str(meta.get("message_id") or ""))
                    verified = bool(source and source.conversation_id == cid and source.role == "user" and body in source.content)
                    MemoryRepository.apply(session, user_id=conversation.user_id,
                        candidate=MemoryCandidate(value=body[:4000], predicate="legacy_" + digest(body)[:24],
                            source_type="user_explicit" if verified else "legacy"),
                        scope="user" if verified else "conversation", cid=cid,
                        source_at=source.create_time - timedelta(hours=8) if verified else utcnow(),
                        operation_id=operation_id, sources=[{"legacy_id": legacy_id, "legacy_source": source_name,
                            "conversation_id": cid, "message_id": source.id if verified else ""}])
                    session.add(MemoryJob(id=operation_id, user_id=conversation.user_id, kind="legacy_import",
                        status="completed", payload={"legacy_id": legacy_id, "source": source_name}))
                    counts["imported"] += 1
                session.commit()
        offset += len(page["ids"])
