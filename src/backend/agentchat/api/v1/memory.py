import asyncio
from functools import partial

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlmodel import select

from agentchat.api.responses.builder import resp_200
from agentchat.api.services.user import UserPayload, get_login_user
from agentchat.database.models.memory import MemoryJob, utcnow
from agentchat.database.session import session_getter
from agentchat.schemas.memory import MemoryCreate, MemoryPreferences, MemoryUpdate
from agentchat.services.memory.repository import MemoryConflict, MemoryPermission, MemoryRepository

router = APIRouter(prefix="/memory", tags=["Memory"])


async def call(fn, *args, **kwargs):
    try:
        return resp_200(data=await asyncio.to_thread(partial(fn, *args, **kwargs)))
    except MemoryPermission as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except MemoryConflict as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@router.get("/preferences")
async def preferences(user: UserPayload = Depends(get_login_user)):
    return await call(MemoryRepository.preferences, user.user_id)


@router.put("/preferences")
async def set_preferences(req: MemoryPreferences, user: UserPayload = Depends(get_login_user)):
    return await call(MemoryRepository.preferences, user.user_id, req.model_dump())


@router.get("/items")
async def items(offset: int = Query(0, ge=0), limit: int = Query(20, ge=1, le=100), status: str = "",
                type: str = "", scope: str = "", entity_key: str = "", user: UserPayload = Depends(get_login_user)):
    return await call(MemoryRepository.listing, user.user_id, offset, limit, status=status, type=type, scope=scope, entity_key=entity_key)


@router.post("/items")
async def create(req: MemoryCreate, user: UserPayload = Depends(get_login_user)):
    return await call(MemoryRepository.create, user.user_id, req)


@router.get("/items/{memory_id}")
async def detail(memory_id: str, user: UserPayload = Depends(get_login_user)):
    return await call(MemoryRepository.detail, user.user_id, memory_id)


@router.patch("/items/{memory_id}")
async def modify(memory_id: str, req: MemoryUpdate, user: UserPayload = Depends(get_login_user)):
    return await call(MemoryRepository.modify, user.user_id, memory_id, req)


@router.get("/items/{memory_id}/sources/{message_id}")
async def source(memory_id: str, message_id: str, user: UserPayload = Depends(get_login_user)):
    return await call(MemoryRepository.source, user.user_id, memory_id, message_id)


@router.get("/context/{conversation_id}")
async def context(conversation_id: str, user: UserPayload = Depends(get_login_user)):
    return await call(MemoryRepository.load_context, user.user_id, conversation_id)


@router.post("/context/{conversation_id}/end")
async def end_activity(conversation_id: str, user: UserPayload = Depends(get_login_user)):
    return await call(MemoryRepository.end_activity, user.user_id, conversation_id)


def job_list(user_id, offset, limit):
    with session_getter() as session:
        rows = session.exec(select(MemoryJob).where(MemoryJob.user_id == user_id).order_by(
            MemoryJob.created_at.desc()).offset(offset).limit(limit)).all()
        return [r.model_dump(exclude={"lease_token", "payload"}) for r in rows]


@router.get("/jobs")
async def jobs(offset: int = Query(0, ge=0), limit: int = Query(30, ge=1, le=100), user: UserPayload = Depends(get_login_user)):
    return await call(job_list, user.user_id, offset, limit)


def retry_job(user_id, job_id):
    with session_getter() as session:
        row = session.get(MemoryJob, job_id)
        if row is None or row.user_id != user_id:
            raise MemoryPermission("任务不存在或无权访问")
        if row.status != "failed":
            raise MemoryConflict("只能重试失败的任务")
        row.status, row.attempts, row.error, row.available_at = "pending", 0, "", utcnow()
        session.add(row)
        session.commit()
        return {"id": job_id, "status": "pending"}


@router.post("/jobs/{job_id}/retry")
async def retry(job_id: str, user: UserPayload = Depends(get_login_user)):
    return await call(retry_job, user.user_id, job_id)


@router.get("/results/{result_id}")
async def result(result_id: str, offset: int = Query(0, ge=0), limit: int = Query(8000, ge=1, le=16000),
                 keyword: str = "", user: UserPayload = Depends(get_login_user)):
    return await call(MemoryRepository.read_result, user.user_id, result_id, offset, limit, keyword)
