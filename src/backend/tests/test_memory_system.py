"""Memory acceptance checks use real SQL transactions and graph execution.

External model/embedding quality is measured separately by scripts/evaluate_memory.py.
"""
import asyncio
import os
from uuid import uuid4
from contextlib import contextmanager
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import inspect, text
from sqlmodel import Session, SQLModel, create_engine, select

from agentchat.settings import app_settings

if not app_settings.database:
    app_settings.database = {"url": "sqlite:///:memory:"}

from agentchat.database.memory_migration import migrate_memory
from agentchat.database.models.agent import AgentTable
from agentchat.database.models.conversation import ConversationTable
from agentchat.database.models.history import HistoryTable
from agentchat.database.models.memory import ConversationContext, MemoryItem, MemoryJob, MemoryRevision, ToolResult, utcnow
from agentchat.schemas.memory import MemoryBatch, MemoryCandidate, MemoryCreate, MemoryUpdate
from agentchat.services.memory import repository, retrieval, worker
from agentchat.services.memory.context import ContextBudgetMiddleware, ContextCapacityError, budget_for, input_tokens, memory_run, tokens
from agentchat.services.memory.repository import MemoryConflict, MemoryPermission, MemoryRepository as Repo
from agentchat.services.memory.retrieval import MemoryIndex
from agentchat.services.memory.worker import MemoryWorker


@pytest.fixture
def memory_db(tmp_path, monkeypatch):
    mysql_url = os.environ.get('AGENTCHAT_TEST_MYSQL')
    bootstrap = None
    name = 'agentchat_memory_test_' + uuid4().hex[:12]
    if mysql_url:
        from sqlalchemy.engine import make_url
        url = make_url(mysql_url)
        bootstrap = create_engine(url)
        with bootstrap.begin() as conn:
            conn.execute(text(f'CREATE DATABASE `{name}` CHARACTER SET utf8mb4'))
        engine = create_engine(url.set(database=name))
    else:
        engine = create_engine('sqlite:///' + (tmp_path / 'memory.db').as_posix(), connect_args={"check_same_thread": False, "timeout": 30})
    SQLModel.metadata.create_all(engine)
    migrate_memory(engine)
    @contextmanager
    def sessions():
        with Session(engine) as session:
            yield session
    for module in (repository, retrieval, worker):
        monkeypatch.setattr(module, 'session_getter', sessions)
    monkeypatch.setattr(app_settings, 'memory', {"vector_path": str(tmp_path/'index'),"result_path":str(tmp_path/'results')})
    monkeypatch.setattr(app_settings, 'context', {})
    with Session(engine) as session:
        session.add(AgentTable(id='agent', name='assistant', user_id='u', logo_url='', enable_memory=True))
        for cid, uid in [('a','u'),('b','u'),('other','v')]:
            session.add(ConversationTable(conversation_id=cid, user_id=uid, agent_id='agent', name=cid))
        session.commit()
    memory_run.set(None)
    yield engine
    memory_run.set(None)
    engine.dispose()
    if bootstrap:
        with bootstrap.begin() as conn:
            conn.execute(text(f'DROP DATABASE `{name}`'))
        bootstrap.dispose()


def add_history(engine, cid='a', seq=1, value='我喜欢中文回答', **fields):
    with Session(engine) as session:
        row = HistoryTable(id=f'{cid}-{seq}', conversation_id=cid, seq=seq, role='user', content=value,
            turn_id=f'turn-{seq}', memory_write_enabled=True, agent_id='agent', create_time=utcnow()+timedelta(hours=8), **fields)
        session.add(row); session.commit(); session.refresh(row)
        return row.model_dump()


def create(value='中文', predicate='preferred_language', **kw):
    return Repo.create('u', MemoryCreate(value=value, predicate=predicate, **kw))


def test_user_scope_cross_conversation_update_and_isolation(memory_db):
    a = create(conversation_id='a')
    assert Repo.eligible_items('u','b','user')[0]['id'] == a['id']
    b = create('英文', conversation_id='b')
    assert b['id'] == a['id'] and b['version'] == 2
    assert Repo.eligible_items('u','a','user')[0]['value'] == '英文'
    assert Repo.eligible_items('v','other','user') == []
    with pytest.raises(MemoryPermission): Repo.eligible_items('v','a','user')
    with pytest.raises(MemoryPermission): Repo.detail('v', a['id'])
    with pytest.raises(MemoryPermission): Repo.modify('v',a['id'],MemoryUpdate(expected_version=2,action='delete'))
    with pytest.raises(MemoryPermission): create(scope='conversation',conversation_id='other')


def test_conversation_scope_and_conditions(memory_db):
    create()
    local = create('本会话用英文',scope='conversation',conversation_id='a')
    assert [r['id'] for r in Repo.eligible_items('u','a','conversation')] == [local['id']]
    assert Repo.eligible_items('u','b','conversation') == []
    assert len(Repo.eligible_items('u','a','user')) == 2
    create('正式场景用英文',conditions={'task':'formal'})
    assert len(Repo.eligible_items('u','b','user')) == 2


def test_version_conflict_and_history(memory_db):
    a=create()
    b=Repo.modify('u',a['id'],MemoryUpdate(expected_version=1,value='英文'))
    assert b['version']==2
    with pytest.raises(MemoryConflict): Repo.modify('u',a['id'],MemoryUpdate(expected_version=1,value='旧值'))
    detail=Repo.detail('u',a['id'])
    assert detail['history'][-1]['old_value']=='中文' and detail['history'][-1]['new_value']=='英文'


def test_delete_scrubs_versions_blocks_older_jobs_and_explicit_restore(memory_db):
    a=create()
    deleted=Repo.modify('u',a['id'],MemoryUpdate(expected_version=1,action='delete'))
    assert deleted['value']=='' and deleted['status']=='deleted'
    assert Repo.eligible_items('u','b','user')==[]
    assert all(r['old_value']==r['new_value']=='' for r in Repo.detail('u',a['id'])['history'])
    with Session(memory_db) as session:
        item=Repo.apply(session,user_id='u',candidate=MemoryCandidate(value='旧值',predicate='preferred_language'),
            scope='user',cid='a',source_at=utcnow()+timedelta(days=1),operation_id='old-delayed')
        session.commit()
        assert item.status=='deleted'
    restored=create('重新记住英文')
    assert restored['status']=='active' and restored['version']>deleted['version']


def test_delayed_old_source_cannot_override_explicit_correction(memory_db):
    a=create()
    old=utcnow()-timedelta(days=1)
    with Session(memory_db) as session:
        item=Repo.apply(session,user_id='u',candidate=MemoryCandidate(value='英文',predicate='preferred_language'),
            scope='user',cid='a',source_at=old,operation_id='late')
        session.commit()
        assert item.id==a['id'] and item.value=='中文'


def test_uncertain_conflict_confirmation_and_future_update(memory_db):
    a=create()
    with Session(memory_db) as session:
        c=Repo.apply(session,user_id='u',candidate=MemoryCandidate(value='英文',predicate='preferred_language',source_type='uncertain'),
            scope='user',cid='b',source_at=utcnow(),operation_id='uncertain')
        session.commit(); session.refresh(c); candidate=c.model_dump()
    assert candidate['status']=='needs_review'
    assert Repo.eligible_items('u','b','user')[0]['id']==a['id']
    accepted=Repo.modify('u',candidate['id'],MemoryUpdate(expected_version=1,action='confirm'))
    assert Repo.eligible_items('u','a','user')[0]['value']=='英文'
    newer=create('简体中文')
    assert newer['id']==accepted['id']
    assert len(Repo.eligible_items('u','b','user'))==1


def test_multiple_values_and_procedural_review(memory_db):
    create('游泳',predicate='hobby',cardinality='multiple')
    create('跑步',predicate='hobby',cardinality='multiple')
    create('游泳',predicate='hobby',cardinality='multiple')
    assert Repo.listing('u',status='active')['total']==2
    advice=create('先检查接口，再检查网络',predicate='debug_steps',type='procedural')
    assert advice['status']=='needs_review'


@pytest.mark.parametrize('value',['api_key: sk-testlongcredential123456','密码：abcdefg','Bearer abcdefghijklmnop'])
def test_credentials_excluded(memory_db,value):
    with pytest.raises(ValueError): create(value)


def test_trigger_overlap_fixed_claims_empty_progress_and_no_per_turn_jobs(memory_db):
    add_history(memory_db,seq=1)
    Repo.start_run('u','a','run','agent')
    Repo.finish_run('u','a','run','completed')
    with Session(memory_db) as session: assert session.exec(select(MemoryJob)).all()==[]
    first=Repo.end_activity('u','a')
    assert Repo.end_activity('u','a')==first
    claimed=MemoryWorker.claim()
    add_history(memory_db,seq=2,value='下一轮')
    second=Repo.end_activity('u','a')
    assert second != first
    with Session(memory_db) as session:
        assert session.get(MemoryJob,first).end_seq==1
        assert session.get(MemoryJob,second).start_seq==2
    assert MemoryWorker.claim() is None
    MemoryWorker.save_batches(claimed,[])
    MemoryWorker.commit_extract(claimed,[])
    assert Repo.load_context('u','a')['context']['memory_through_seq']==1
    assert MemoryWorker.claim()['id']==second


def test_idle_and_active_run_protection(memory_db):
    add_history(memory_db)
    Repo.start_run('u','a','run','agent')
    with pytest.raises(MemoryConflict): Repo.end_activity('u','a')
    with pytest.raises(MemoryConflict): Repo.start_run('u','a','second','agent')
    Repo.finish_run('u','a','run','completed')
    assert Repo.end_activity('u','a','idle',now=utcnow()+timedelta(seconds=1199)) is None
    assert Repo.end_activity('u','a','idle',now=utcnow()+timedelta(seconds=1201))


def test_worker_extracts_once_with_valid_evidence(memory_db):
    row=add_history(memory_db)
    Repo.end_activity('u','a')
    job=MemoryWorker.claim()
    extractor=AsyncMock(return_value=MemoryBatch(candidates=[MemoryCandidate(predicate='preferred_language',value='中文',
        source_refs=[row['id']],evidence_quote='我喜欢中文回答')]))
    asyncio.run(MemoryWorker(extractor=extractor).execute(job))
    assert extractor.await_count==1
    assert Repo.eligible_items('u','b','user')[0]['value']=='中文'
    with Session(memory_db) as session:
        assert session.get(MemoryJob,job['id']).status=='completed'
        assert len(session.exec(select(MemoryRevision)).all())==1


def test_disable_reenable_invalidates_prepared_extraction(memory_db):
    row=add_history(memory_db)
    Repo.end_activity('u','a'); job=MemoryWorker.claim()
    output=[[MemoryCandidate(predicate='preferred_language',value='中文',source_refs=[row['id']],evidence_quote='中文').model_dump(mode='json')]]
    MemoryWorker.save_batches(job,output)
    Repo.preferences('u',{'read_enabled':True,'write_enabled':False,'scope':'user'})
    Repo.preferences('u',{'read_enabled':True,'write_enabled':True,'scope':'user'})
    MemoryWorker.commit_extract(job,output)
    assert Repo.eligible_items('u','b','user')==[]
    assert Repo.load_context('u','a')['context']['memory_through_seq']==1


def test_bad_sources_and_assistant_only_fact_are_rejected(memory_db):
    add_history(memory_db)
    with Session(memory_db) as session:
        session.add(HistoryTable(id='assistant',conversation_id='a',seq=2,role='assistant',content='用户是医生',memory_write_enabled=True,create_time=utcnow()+timedelta(hours=8)))
        session.commit()
    Repo.end_activity('u','a');job=MemoryWorker.claim()
    outputs=[[MemoryCandidate(value='医生',predicate='occupation',source_refs=['assistant'],evidence_quote='用户是医生').model_dump(mode='json'),
              MemoryCandidate(value='外来消息',predicate='occupation',source_refs=['other-1'],evidence_quote='外来消息').model_dump(mode='json')]]
    MemoryWorker.save_batches(job,outputs);MemoryWorker.commit_extract(job,outputs)
    assert Repo.listing('u')['total']==0


def test_expired_lease_reclaim_old_owner_blocked(memory_db):
    add_history(memory_db);Repo.end_activity('u','a');first=MemoryWorker.claim()
    with Session(memory_db) as session:
        job=session.get(MemoryJob,first['id']);job.lease_until=utcnow()-timedelta(seconds=1);session.add(job);session.commit()
    second=MemoryWorker.claim()
    assert first['id']==second['id'] and first['lease_token']!=second['lease_token']
    with pytest.raises(MemoryConflict): MemoryWorker.commit_extract(first,[])
    MemoryWorker.commit_extract(second,[])


def test_private_tool_results_paging_and_idempotence(memory_db):
    result=Repo.tool_event('u','a','run','call','search',{'q':'test'})
    again=Repo.tool_event('u','a','run','call','search',{},'全文ABC全文','completed')
    assert result==again
    assert Repo.read_result('u',result,0,3)['content']=='全文A'
    assert Repo.read_result('u',result,0,3,'ABC')['offset']==2
    with pytest.raises(MemoryPermission): Repo.read_result('v',result)


def test_real_chroma_sql_revalidation_and_budget(memory_db,tmp_path):
    import chromadb
    from chromadb.config import Settings
    col=chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False)).get_or_create_collection('test-'+tmp_path.name.replace('_','-'),metadata={'hnsw:space':'cosine'})
    async def embed(value): return [1.,0.,0.] if '中文' in value else [0.,1.,0.]
    index=MemoryIndex(collection=col,embed=embed)
    item=create()
    asyncio.run(index.synchronize({'payload':{'memory_id':item['id'],'version':1}}))
    assert asyncio.run(index.search('u','b','user','中文'))[0]['value']=='中文'
    assert asyncio.run(index.search('u','b','conversation','中文'))==[]
    Repo.modify('u',item['id'],MemoryUpdate(expected_version=1,action='delete'))
    assert asyncio.run(index.search('u','a','user','中文'))==[]
    asyncio.run(index.synchronize({'payload':{'memory_id':item['id'],'version':1}}))
    assert col.count()==0 and Repo.detail('u',item['id'])['purge_status']=='completed'


def test_capacity_limits_schema_accounting_and_protected_input(memory_db,monkeypatch):
    from langchain_core.messages import HumanMessage
    model=SimpleNamespace(metadata={'agentchat_capacity':{'context_window':32000,'input_limit':28000,'max_output_tokens':4000}})
    budget=budget_for(model)
    assert budget['input_limit']==28000 and budget['output_tokens']==4000
    msgs=[HumanMessage(content='很长的问题'*10000)]
    base=input_tokens(msgs)
    assert input_tokens(msgs,[{'type':'function','function':{'name':'tool','description':'说明'*1000,'parameters':{}}}])>base
    middleware=ContextBudgetMiddleware(model,[])
    with pytest.raises(ContextCapacityError):asyncio.run(middleware.abefore_model({'messages':msgs},None))


def test_compression_replaces_graph_messages_and_preserves_tool_pairs(memory_db,monkeypatch):
    from langchain.agents import create_agent
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
    model=FakeMessagesListChatModel(responses=[AIMessage(content='继续任务')])
    monkeypatch.setattr(app_settings,'context',{'input_limit':12000,'context_window':16000,'output_tokens':1000,'safety_tokens':100})
    messages=[HumanMessage(content='背景 '*11000,id='old-user',additional_kwargs={'seq':1}),AIMessage(content='旧回复',id='old-ai',additional_kwargs={'seq':2}),
              HumanMessage(content='保留当前问题',id='new-user'),AIMessage(content='',tool_calls=[{'id':'call','name':'x','args':{}}],id='tool-ai'),ToolMessage(content='真实结果',tool_call_id='call',id='tool-result')]
    summarizer=AsyncMock(return_value={'goal':'继续当前任务','constraints':['保留当前问题'],'facts':[]})
    middleware=ContextBudgetMiddleware(model,[],summarizer=summarizer)
    agent=create_agent(model=model,tools=[],middleware=[middleware])
    result=asyncio.run(agent.ainvoke({'messages':messages}))
    ids=[m.id for m in result['messages']]
    assert 'old-user' not in ids and 'old-ai' not in ids
    assert 'new-user' in ids and 'tool-ai' in ids and 'tool-result' in ids
    assert summarizer.await_count==1


def test_migration_repeatable_and_reconstructs_old_schema(memory_db):
    engine=memory_db
    SQLModel.metadata.drop_all(engine)
    with engine.begin() as conn:
        conn.execute(text('DROP TABLE memory_schema_version'))
    # Use the real metadata minus just the new columns to reproduce an old installation.
    from sqlalchemy import MetaData
    legacy=MetaData()
    remove={'history':{'seq','turn_id','agent_id','completion_status','memory_write_enabled','memory_scope','memory_write_epoch','memory_agent_epoch'},
            'agent':{'memory_read_enabled','memory_write_enabled','memory_write_epoch'},'llm':{'context_window','input_limit','max_output_tokens'}}
    for name, table in SQLModel.metadata.tables.items():
        if name in remove:
            clone=table.to_metadata(legacy)
            for idx in list(clone.indexes):
                if any(c.name in remove[name] for c in idx.columns):clone.indexes.remove(idx)
            for col in remove[name]:clone._columns.remove(clone.c[col])
        elif name not in {'conversation_context','memory_item','memory_revision','memory_preference','memory_job','tool_result'}:
            table.to_metadata(legacy)
    legacy.create_all(engine)
    with engine.begin() as c:
        c.execute(text("INSERT INTO history(id,content,conversation_id,role,token_usage,events) VALUES ('b','two','a','assistant',0,'[]'),('a','one','a','user',0,'[]')"))
    SQLModel.metadata.create_all(engine)
    migrate_memory(engine);migrate_memory(engine)
    with engine.connect() as c:
        assert c.execute(text('SELECT id,seq,memory_write_enabled FROM history ORDER BY seq')).all()==[('a',1,0),('b',2,0)]
        assert c.execute(text('SELECT COUNT(*) FROM memory_schema_version')).scalar()==2
    assert 'memory_scope' in {c['name'] for c in inspect(engine).get_columns('history')}


def test_oversized_extraction_ranges_are_lossless_and_plan_is_stable(memory_db, monkeypatch):
    monkeypatch.setattr(app_settings, 'memory', {**app_settings.memory, 'batch_tokens': 300})
    row = add_history(memory_db, value='中文证据：喜欢详细解释。'*500)
    batches = MemoryWorker.batches([row])
    assert len(batches) > 1 and all(tokens(b) <= 300 for b in batches)
    assert ''.join(r['content'] for batch in batches for r in batch) == row['content']
    Repo.end_activity('u', 'a'); job = MemoryWorker.claim()
    plan = MemoryWorker.save_plan(job, batches)['plan']
    assert MemoryWorker.save_plan(job, [])['plan'] == plan
    assert all('content' not in r for b in plan for r in b)


def test_agent_disable_reenable_invalidates_prepared_extraction(memory_db, monkeypatch):
    from agentchat.database.dao import agent as agent_dao
    monkeypatch.setattr(agent_dao, 'session_getter', repository.session_getter)
    row = add_history(memory_db)
    Repo.end_activity('u', 'a'); job = MemoryWorker.claim()
    candidate = MemoryCandidate(predicate='preferred_language', value='中文', source_refs=[row['id']], evidence_quote='中文')
    asyncio.run(agent_dao.AgentDao.update_agent_by_id('agent', {'memory_write_enabled': False}))
    asyncio.run(agent_dao.AgentDao.update_agent_by_id('agent', {'memory_write_enabled': True}))
    MemoryWorker.commit_extract(job, [[candidate.model_dump(mode='json')]])
    assert Repo.listing('u')['total'] == 0


def test_explicit_mutation_checks_loaded_ids_scope_epoch_and_intent(memory_db, monkeypatch):
    from agentchat.services.memory import explicit
    item = create()
    run = {'user_id':'u', 'conversation_id':'a', 'agent_id':'agent', 'agent_epoch':0,
           'write_enabled':True, 'write_epoch':0, 'scope':'user', 'memory_ids':[], 'raw_input':'请忘记语言偏好'}
    req = MemoryUpdate(expected_version=1, action='delete')
    with pytest.raises(MemoryPermission): Repo.modify('u', item['id'], req, authorization=run)
    run['memory_ids'] = [item['id']]
    Repo.preferences('u', {'read_enabled':True, 'write_enabled':True, 'scope':'conversation'})
    run['scope'] = 'conversation'
    with pytest.raises(MemoryPermission): Repo.modify('u', item['id'], req, authorization=run)
    monkeypatch.setattr(explicit.ModelManager, 'get_chat_model', lambda: object())
    monkeypatch.setattr(explicit, 'structured_call', AsyncMock(return_value=explicit.ExplicitIntent(action='none', authorization_quote='')))
    with pytest.raises(MemoryPermission): asyncio.run(explicit.verify_intent(run, 'forget'))
    assert Repo.detail('u', item['id'])['status'] == 'active'


def test_tool_verified_episodic_memory_and_forged_manual_are_reviewed(memory_db):
    row = add_history(memory_db, value='本次部署完成')
    result_id = Repo.tool_event('u','a',row['turn_id'],'deploy','deploy',{},'健康检查通过 HTTP 200','completed')
    Repo.end_activity('u','a'); job = MemoryWorker.claim()
    valid = MemoryCandidate(type='episodic', entity_key='project:demo', predicate='deployment_result',
        value='部署后健康检查通过', source_refs=[row['id']], tool_refs=[result_id],
        source_type='verified_result', evidence_quote='健康检查通过 HTTP 200')
    forged = MemoryCandidate(predicate='claim', value='不应自动确认', source_refs=[row['id']],
        source_type='manual', evidence_quote='部署完成')
    MemoryWorker.commit_extract(job, [[valid.model_dump(mode='json'), forged.model_dump(mode='json')]])
    assert Repo.listing('u', type='episodic')['items'][0]['status'] == 'active'
    assert Repo.listing('u', status='needs_review')['total'] == 1


def test_compression_fallback_and_invalid_summary_references(memory_db, monkeypatch):
    from langchain_core.messages import AIMessage, HumanMessage
    from agentchat.services.memory import context
    monkeypatch.setattr(app_settings, 'context', {'input_limit':12000,'context_window':16000,'output_tokens':1000,'safety_tokens':100})
    messages = [HumanMessage(content='解释原理 '*5000, id='old'), AIMessage(content='尚未完成', id='answer'),
                HumanMessage(content='继续，不要部署', id='current')]
    middleware = ContextBudgetMiddleware(SimpleNamespace(metadata={}), [], summarizer=AsyncMock(side_effect=TimeoutError))
    result = asyncio.run(middleware.abefore_model({'messages':messages}, None))
    assert result['messages'][1].additional_kwargs['summary']['compression_mode'] == 'literal_fallback'
    assert result['messages'][-1].id == 'current'
    monkeypatch.setattr(context, 'structured_call', AsyncMock(return_value=context.ContextSummary(
        facts=[{'text':'凭空事实', 'source_refs':['nonexistent']}])) )
    with pytest.raises(ContextCapacityError): asyncio.run(context.summarize(None, messages[:2], {}, 16000))


def test_command_tool_result_is_externalized_and_authorized(memory_db, monkeypatch):
    from langchain_core.messages import ToolMessage
    from langgraph.types import Command
    monkeypatch.setattr(app_settings, 'context', {'tool_tokens':200})
    memory_run.set({'user_id':'u','conversation_id':'a','run_id':'run'})
    request = SimpleNamespace(tool_call={'id':'call','name':'search','args':{}})
    content = '完整结果 '*3000
    middleware = ContextBudgetMiddleware(SimpleNamespace(metadata={}), [])
    handler = AsyncMock(return_value=Command(update={'messages':[ToolMessage(content=content, tool_call_id='call')], 'custom_state':7}))
    result = asyncio.run(middleware.awrap_tool_call(request, handler))
    assert result.update['custom_state'] == 7
    assert tokens(result.update['messages'][0].content) <= 200
    with Session(memory_db) as session:
        saved = session.exec(select(ToolResult)).one()
        assert Repo.read_result('u', saved.id, 0, len(content))['content'] == content
        assert saved.content == '' and saved.content_path


def test_index_concurrent_old_version_cannot_remove_newer_index(memory_db, tmp_path):
    import chromadb
    from chromadb.config import Settings
    col = chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False)).get_or_create_collection('race-'+tmp_path.name.replace('_','-'), metadata={'hnsw:space':'cosine'})
    item = create()
    index = MemoryIndex(collection=col)
    async def embed(value):
        if value == '中文':
            newer = Repo.modify('u', item['id'], MemoryUpdate(expected_version=1, value='英文'))
            await index.synchronize({'payload':{'memory_id':item['id'],'version':newer['version']}})
        return [1.,0.,0.]
    index._embed = embed
    asyncio.run(index.synchronize({'payload':{'memory_id':item['id'],'version':1}}))
    assert col.get()['ids'] == [item['id']+':2']
    assert asyncio.run(index.search('u','b','user','英文'))[0]['version'] == 2


def test_legacy_import_owner_quarantine_repeat_and_review(memory_db, monkeypatch):
    from agentchat.services.memory import legacy
    monkeypatch.setattr(legacy, 'session_getter', repository.session_getter)
    class Collection:
        def get(self, *, offset=0, **kwargs):
            return {'ids':[],'metadatas':[]} if offset else {'ids':['good','bad'], 'metadatas':[
                {'run_id':'a','user_id':'u','data':'喜欢中文'}, {'run_id':'a','user_id':'v','data':'私密资料'}]}
    result = legacy.import_legacy(Collection(), source_name='fixture')
    assert result == {'imported':1,'quarantined':1,'skipped':0}
    assert legacy.import_legacy(Collection(), source_name='fixture')['skipped'] == 2
    assert Repo.listing('u', status='needs_review')['total'] == 1
    assert Repo.eligible_items('u', 'b', 'user') == []


def test_memory_api_real_jwt_crud_sources_and_isolation(memory_db, monkeypatch):
    import json
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from agentchat.api.v1 import memory as api
    from agentchat.auth import AuthJWT
    monkeypatch.setattr(api, 'session_getter', repository.session_getter)
    monkeypatch.setattr(AuthJWT, '_secret_key', 'isolated-test-signing-key-only-64-characters-0000000000000000000000')
    monkeypatch.setattr(AuthJWT, '_token_location', {'headers'})
    app = FastAPI()
    @app.middleware('http')
    async def authenticated(request, call_next):
        request.state.is_whitelisted = False
        return await call_next(request)
    app.include_router(api.router, prefix='/api/v1')
    token = AuthJWT().create_access_token(subject=json.dumps({'user_id':'u','role':'admin'}))
    foreign = AuthJWT().create_access_token(subject=json.dumps({'user_id':'v','role':'admin'}))
    with TestClient(app) as client:
        assert client.get('/api/v1/memory/items').status_code == 401
        client.headers['Authorization'] = 'Bearer '+token
        response = client.post('/api/v1/memory/items', json={'value':'中文','predicate':'preferred_language'})
        assert response.status_code == 200, response.text
        item = response.json()['data']
        assert client.get('/api/v1/memory/items').json()['data']['total'] == 1
        assert client.patch('/api/v1/memory/items/'+item['id'],json={'expected_version':1,'value':'英文'}).status_code == 200
        assert client.patch('/api/v1/memory/items/'+item['id'],json={'expected_version':1,'value':'旧值'}).status_code == 409
        client.headers['Authorization'] = 'Bearer '+foreign
        assert client.get('/api/v1/memory/items/'+item['id']).status_code == 404
        assert client.post('/api/v1/memory/context/a/end').status_code == 404
        client.headers['Authorization'] = 'Bearer '+token
        assert client.patch('/api/v1/memory/items/'+item['id'],json={'expected_version':2,'action':'delete'}).status_code == 200
        assert client.get('/api/v1/memory/items',params={'status':'active'}).json()['data']['total'] == 0


def test_concurrent_version_updates_have_one_winner(memory_db):
    from concurrent.futures import ThreadPoolExecutor
    item = create()
    def update(value):
        try:
            return Repo.modify('u', item['id'], MemoryUpdate(expected_version=1,value=value))['version']
        except MemoryConflict:
            return 'conflict'
    with ThreadPoolExecutor(max_workers=2) as executor:
        result = list(executor.map(update, ['English','简体中文']))
    assert sorted(map(str,result)) == ['2','conflict']


def test_targeted_correction_preserves_identity_and_rejects_scope_forgery(memory_db):
    item = create('中文')
    with Session(memory_db) as session:
        changed = Repo.apply(session, user_id='u', scope='user', cid='b', source_at=utcnow(),
            operation_id='targeted', candidate=MemoryCandidate(target_memory_id=item['id'],
                predicate='renamed_by_model', value='英文', conditions={'invented':'condition'}))
        session.commit()
        assert changed.id == item['id'] and changed.predicate == 'preferred_language'
        assert changed.conditions == {} and changed.value == '英文'
    with pytest.raises(MemoryPermission):
        Repo.create('v', MemoryCreate(target_memory_id=item['id'], predicate='x', value='bad'))
    with pytest.raises(MemoryPermission):
        create('bad', target_memory_id=item['id'], scope='conversation', conversation_id='a')


def test_multiple_value_delete_retains_other_values_and_blocks_recreation(memory_db):
    swim = create('游泳', predicate='hobby', cardinality='multiple')
    run = create('跑步', predicate='hobby', cardinality='multiple')
    Repo.modify('u', swim['id'], MemoryUpdate(expected_version=1, action='delete'))
    assert [r['id'] for r in Repo.eligible_items('u','b','user')] == [run['id']]
    with Session(memory_db) as session:
        deleted = Repo.apply(session, user_id='u', scope='user', cid='a', source_at=utcnow(),
            operation_id='stale-swimming', candidate=MemoryCandidate(value='游泳', predicate='hobby', cardinality='multiple'))
        session.commit()
        assert deleted.status == 'deleted'


def test_forget_disables_source_reextraction_even_under_another_predicate(memory_db):
    source = add_history(memory_db)
    with Session(memory_db) as session:
        item = Repo.apply(session, user_id='u', scope='user', cid='a', source_at=utcnow(),
            operation_id='sourced', candidate=MemoryCandidate(value='中文', predicate='preferred_language',
                source_refs=[source['id']], evidence_quote='中文'))
        session.commit(); mid = item.id
    Repo.modify('u', mid, MemoryUpdate(expected_version=1, action='delete'))
    job_id = Repo.end_activity('u','a')
    job = MemoryWorker.claim()
    while job['id'] != job_id:
        MemoryWorker.finish(job); job = MemoryWorker.claim()
    MemoryWorker.commit_extract(job, [[MemoryCandidate(value='中文',predicate='new_name',source_refs=[source['id']],
        evidence_quote='中文').model_dump(mode='json')]])
    assert Repo.eligible_items('u','b','user') == []


def test_conversation_deletion_cleans_sources_jobs_and_private_results(memory_db):
    from pathlib import Path
    add_history(memory_db)
    shared = create()
    local = create('本会话英文', scope='conversation', conversation_id='a')
    result_id = Repo.tool_event('u','a','r','c','search',{},'private body','completed')
    job_id = Repo.end_activity('u','a')
    with Session(memory_db) as session:
        path = Path(session.get(ToolResult,result_id).content_path)
    assert path.exists()
    with pytest.raises(MemoryPermission): Repo.delete_conversation('v','a')
    Repo.delete_conversation('u','a')
    with Session(memory_db) as session:
        for model, key in ((ConversationTable,'a'),(ConversationContext,'a'),(HistoryTable,'a-1'),
                           (ToolResult,result_id),(MemoryJob,job_id)):
            assert session.get(model,key) is None
        cleanup = session.exec(select(MemoryJob).where(MemoryJob.kind=='file_delete')).one().model_dump()
    MemoryWorker.cleanup(cleanup)
    assert not path.exists()
    assert Repo.detail('u',local['id'])['status'] == 'active'
    # Conversation-only facts stay manageable but never become shared facts.
    assert all(r['id'] != local['id'] for r in Repo.eligible_items('u','b','user'))
    assert Repo.eligible_items('u','b','user')[0]['id'] == shared['id']
    with pytest.raises(MemoryPermission): Repo.read_result('u',result_id)
    with pytest.raises(MemoryPermission): Repo.tool_event('u','a','r','c','x',{},'late','completed')


def test_running_conversation_delete_and_path_escape_are_rejected(memory_db,tmp_path):
    Repo.start_run('u','a','r','agent')
    with pytest.raises(MemoryConflict): Repo.delete_conversation('u','a')
    outside = tmp_path/'outside.txt'; outside.write_text('preserve')
    with pytest.raises(MemoryPermission): MemoryWorker.cleanup({'kind':'file_delete','payload':{'content_path':str(outside)}})
    assert outside.read_text() == 'preserve'
    Repo.finish_run('u','a','r','completed')
    assert Repo.delete_conversation('u','a')['deleted']


def test_semantic_filter_fail_closed_and_revalidates_after_network(memory_db,tmp_path):
    import chromadb
    from chromadb.config import Settings
    col = chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False)).get_or_create_collection(
        'semantic-'+tmp_path.name.replace('_','-'),metadata={'hnsw:space':'cosine'})
    async def embed(_): return [1.,0.,0.]
    item = create('医生',predicate='occupation')
    reject = AsyncMock(return_value=set())
    index = MemoryIndex(collection=col,embed=embed,relevance=reject)
    asyncio.run(index.synchronize({'payload':{'memory_id':item['id'],'version':1}}))
    assert asyncio.run(index.search('u','b','user','解释摘要压缩')) == []
    reject.assert_awaited_once()
    index._relevance = AsyncMock(side_effect=TimeoutError())
    assert asyncio.run(index.search('u','b','user','介绍我的背景')) == []
    async def delete_during_selection(query,candidates):
        Repo.modify('u',item['id'],MemoryUpdate(expected_version=1,action='delete'))
        return {item['id'],'forged'}
    index._relevance = delete_during_selection
    assert asyncio.run(index.search('u','b','user','介绍我的背景')) == []


def test_cleanup_failure_is_automatically_requeued(memory_db):
    with Session(memory_db) as session:
        job = MemoryJob(user_id='u',kind='delete',status='failed',attempts=3,updated_at=utcnow()-timedelta(hours=2))
        session.add(job);session.commit();jid=job.id
    MemoryWorker.repair_cleanup()
    with Session(memory_db) as session:
        row=session.get(MemoryJob,jid)
        assert row.status=='pending' and row.attempts==0


def test_cancelled_extraction_cannot_persist_prepared_candidates(memory_db):
    add_history(memory_db)
    Repo.end_activity('u','a')
    job=MemoryWorker.claim()
    Repo.delete_conversation('u','a')
    with pytest.raises(MemoryConflict):MemoryWorker.save_plan(job,[])
    with pytest.raises(MemoryConflict):MemoryWorker.save_batches(job,[])
    with pytest.raises(MemoryConflict):MemoryWorker.commit_extract(job,[])


def test_initial_model_and_capacity_only_change_are_synchronized(memory_db,monkeypatch):
    from agentchat.database import init_data
    from agentchat.schemas.common import MultiModels
    from agentchat.database.models.llm import LLMTable
    monkeypatch.setattr(app_settings,'multi_models',MultiModels(chat_model={'model_name':'small-test',
        'api_key':'synthetic-test','base_url':'https://example.invalid/v1',
        'context_window':32000,'input_limit':28000,'max_output_tokens':4000}))
    from agentchat.database.dao import llm as dao
    from sqlmodel.ext.asyncio.session import AsyncSession
    from sqlalchemy.ext.asyncio import create_async_engine
    from contextlib import asynccontextmanager
    async_engine=create_async_engine(memory_db.url.set(drivername='mysql+aiomysql' if memory_db.dialect.name=='mysql' else 'sqlite+aiosqlite'))
    @asynccontextmanager
    async def sessions():
        async with AsyncSession(async_engine) as session:yield session
    monkeypatch.setattr(dao,'async_session_getter',sessions)
    monkeypatch.setattr(dao,'session_getter',repository.session_getter)
    async def scenario():
        mid=await init_data._init_default_llm()
        with Session(memory_db) as session:
            assert session.get(LLMTable,mid).input_limit==28000
        app_settings.multi_models.chat_model.input_limit=20000
        assert await init_data._init_default_llm()==mid
        with Session(memory_db) as session:
            assert session.get(LLMTable,mid).input_limit==20000
        await async_engine.dispose()
    asyncio.run(scenario())
