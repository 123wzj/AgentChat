"""Queue current SQL memory versions into the configured (possibly new) collection."""
import argparse
import asyncio
import json


async def reindex(args):
    from agentchat.settings import init_app_settings
    await init_app_settings(args.config)
    from sqlmodel import select
    from agentchat.database.models.memory import MemoryItem
    from agentchat.database.session import session_getter
    from agentchat.services.memory.repository import MemoryRepository
    queued = 0
    # Paginate by the immutable primary key; no embedding request in a transaction.
    cursor = ''
    while True:
        with session_getter() as session:
            rows = session.exec(select(MemoryItem).where(MemoryItem.id > cursor,
                MemoryItem.status == 'active').order_by(MemoryItem.id).limit(100)).all()
            if not rows:
                break
            for row in rows:
                MemoryRepository.index_job(session, row)
            cursor = rows[-1].id
            queued += len(rows)
            session.commit()
    print(json.dumps({'queued_versions': queued, 'note': 'The running memory worker synchronizes these jobs.'}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    asyncio.run(reindex(parser.parse_args()))
