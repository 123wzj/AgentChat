"""Run from src/backend: python -m scripts.migrate_legacy_memory --path memory_db --collection memory."""
import argparse
import asyncio
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Import legacy Chroma memories into owner-checked SQL records")
    parser.add_argument("--path", required=True)
    parser.add_argument("--collection", required=True)
    parser.add_argument("--config", help="Private configuration file, otherwise AGENTCHAT_CONFIG is used")
    args = parser.parse_args()
    from agentchat.settings import init_app_settings
    asyncio.run(init_app_settings(args.config))
    from agentchat.database import engine
    from agentchat.database.memory_migration import migrate_memory
    from sqlmodel import SQLModel
    import chromadb
    from chromadb.config import Settings
    from agentchat.services.memory.legacy import import_legacy
    root = Path(args.path).resolve()
    if not (root / "chroma.sqlite3").is_file():
        raise SystemExit("指定路径不含旧 Chroma 数据库")
    SQLModel.metadata.create_all(engine)
    migrate_memory(engine)
    client = chromadb.PersistentClient(path=str(root), settings=Settings(anonymized_telemetry=False))
    collection = client.get_collection(args.collection)
    print(json.dumps(import_legacy(collection, source_name=f"{root}:{args.collection}"), ensure_ascii=False))


if __name__ == "__main__":
    main()
