"""Additive migration for existing SQLite/MySQL installations. Run before serving."""
from sqlalchemy import inspect, text
from sqlalchemy.schema import CreateColumn
from sqlmodel import SQLModel


def migrate_memory(engine):
    defaults = {
        "history": {"seq": "0", "turn_id": "''", "agent_id": "''",
                    "completion_status": "'completed'", "memory_write_enabled": "0",
                    "memory_scope": "'user'", "memory_write_epoch": "0"},
        "agent": {"memory_read_enabled": "1", "memory_write_enabled": "1"},
        "llm": {"context_window": "256000", "input_limit": "200000", "max_output_tokens": "56000"},
    }
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE IF NOT EXISTS memory_schema_version (version INTEGER PRIMARY KEY)"))
        first_upgrade = not conn.execute(text("SELECT version FROM memory_schema_version WHERE version=1")).first()
        defaults["history"]["memory_agent_epoch"] = "0"
        defaults["agent"]["memory_write_epoch"] = "0"
        for table, columns in defaults.items():
            existing = {c["name"] for c in inspect(conn).get_columns(table)}
            for name, default in columns.items():
                if name not in existing:
                    declaration = str(CreateColumn(SQLModel.metadata.tables[table].c[name]).compile(dialect=engine.dialect))
                    conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {declaration} DEFAULT {default}"))
        second_upgrade = not conn.execute(text("SELECT version FROM memory_schema_version WHERE version=2")).first()
        # Additions introduced while developing v2 are additive too.
        for table, columns in {"memory_item": {"valid_from": "NULL"}, "tool_result": {"content_path": "''"}}.items():
            existing = {c["name"] for c in inspect(conn).get_columns(table)}
            for name, default in columns.items():
                if name not in existing:
                    declaration = str(CreateColumn(SQLModel.metadata.tables[table].c[name]).compile(dialect=engine.dialect))
                    conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {declaration} DEFAULT {default}"))
        if engine.dialect.name == "mysql" and second_upgrade:
            # Source ordering must survive two corrections within the same second.
            for name in ("create_time", "update_time"):
                conn.execute(text(f"ALTER TABLE history MODIFY COLUMN {name} DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6)"))
        if not first_upgrade:
            if second_upgrade:
                conn.execute(text("INSERT INTO memory_schema_version(version) VALUES (2)"))
            return
        # Old rows were never eligible for automatic extraction. Migration must
        # not silently turn historical private messages into new user memories.
        rows = conn.execute(text("SELECT id, conversation_id FROM history ORDER BY conversation_id, create_time, id")).all()
        seqs = {}
        for row in rows:
            seqs[row.conversation_id] = seqs.get(row.conversation_id, 0) + 1
            conn.execute(text("UPDATE history SET seq=:seq WHERE id=:id AND seq=0"), {"seq": seqs[row.conversation_id], "id": row.id})
        if "uq_history_conversation_seq" not in {idx["name"] for idx in inspect(conn).get_indexes("history")}:
            conn.execute(text("CREATE UNIQUE INDEX uq_history_conversation_seq ON history (conversation_id, seq)"))
        contexts = set(conn.execute(text("SELECT conversation_id FROM conversation_context")).scalars())
        for row in conn.execute(text("SELECT conversation_id, user_id, summary, summary_last_time FROM conversation")).mappings():
            if row["conversation_id"] in contexts or not row["summary"]:
                continue
            through = conn.execute(text("SELECT COALESCE(MAX(seq),0) FROM history WHERE conversation_id=:cid AND create_time<=:boundary"),
                                   {"cid": row["conversation_id"], "boundary": row["summary_last_time"]}).scalar()
            from agentchat.database.models.memory import ConversationContext
            conn.execute(ConversationContext.__table__.insert().values(
                conversation_id=row["conversation_id"], user_id=row["user_id"],
                summary={"legacy_summary": row["summary"], "needs_rebuild": not bool(through)}, summary_through_seq=through))
        if not conn.execute(text("SELECT version FROM memory_schema_version WHERE version=1")).first():
            conn.execute(text("INSERT INTO memory_schema_version(version) VALUES (1)"))
        conn.execute(text("INSERT INTO memory_schema_version(version) VALUES (2)"))
