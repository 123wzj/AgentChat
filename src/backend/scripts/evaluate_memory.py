"""Run labelled synthetic scenarios against production memory components.

python -m scripts.evaluate_memory --config agentchat/config.local.simple.yaml --output ../../docs/evaluations/memory.json
No application database is touched. Real model calls incur provider usage.
"""
import argparse
import asyncio
import json
import tempfile
import time
from contextlib import contextmanager, ExitStack
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

from scripts.memory_corpus import corpus


async def evaluate(args):
    from agentchat.settings import app_settings, init_app_settings
    await init_app_settings(args.config)
    from langchain_core.callbacks import BaseCallbackHandler
    from langchain_core.messages import HumanMessage, AIMessage
    from langchain_openai import ChatOpenAI
    from openai import AsyncOpenAI
    from sqlmodel import SQLModel, Session, create_engine
    with tempfile.TemporaryDirectory(prefix='agentchat-memory-eval-', ignore_cleanup_errors=True) as temporary:
        app_settings.database = {'url':'sqlite:///'+(Path(temporary)/'memory.db').as_posix()}
        app_settings.mysql = {}
        app_settings.memory = {**app_settings.memory, 'result_path':str(Path(temporary)/'results'),
            'vector_path':str(Path(temporary)/'vectors')}
        from agentchat.database.models.agent import AgentTable
        from agentchat.database.models.conversation import ConversationTable
        from agentchat.database.models.history import HistoryTable
        from agentchat.database.models.memory import utcnow
        from agentchat.database.memory_migration import migrate_memory
        from agentchat.schemas.memory import MemoryCreate
        from agentchat.services.memory import context, repository, retrieval, worker
        from agentchat.services.memory.repository import MemoryRepository as Repo, canonical
        from agentchat.services.memory.worker import MemoryWorker
        from agentchat.core.models.manager import ModelManager
        engine=create_engine(app_settings.database['url'],connect_args={'check_same_thread':False})
        SQLModel.metadata.create_all(engine); migrate_memory(engine)
        @contextmanager
        def sessions():
            with Session(engine) as session:
                yield session
        config=app_settings.multi_models.chat_model
        model=ChatOpenAI(model=args.model or config.model_name,api_key=config.api_key,base_url=config.base_url,
            max_retries=0,timeout=60,temperature=0,metadata={'agentchat_capacity':{
                'context_window':config.context_window,'input_limit':config.input_limit,'max_output_tokens':config.max_output_tokens}})
        class Usage(BaseCallbackHandler):
            def __init__(self): self.calls=0; self.input=0; self.output=0; self.missing=0
            def on_llm_end(self, response, **kwargs):
                self.calls += 1
                for generations in response.generations:
                    usage=getattr(generations[0].message,'usage_metadata',None)
                    if usage:
                        self.input+=usage.get('input_tokens',0);self.output+=usage.get('output_tokens',0)
                    else: self.missing+=1
        embed_config=app_settings.multi_models.embedding
        embed_client=AsyncOpenAI(api_key=embed_config.api_key or config.api_key,
            base_url=args.embedding_base_url or embed_config.base_url,timeout=20,max_retries=0)
        async def embed(text):
            reply=await embed_client.embeddings.create(model=args.embedding_model or embed_config.model_name,input=text)
            return reply.data[0].embedding
        embed_status={'available':False}
        try:
            await embed('synthetic memory evaluation probe')
            embed_status={'available':True}
        except Exception as error:
            embed_status['error_type']=type(error).__name__
            embed_status['http_status']=getattr(error,'status_code',None)
        cases=corpus()
        if args.cases: cases=[c for c in cases if c['id'] in args.cases.split(',')]
        if args.limit: cases=cases[:args.limit]
        output=Path(args.output).resolve();output.parent.mkdir(parents=True,exist_ok=True)
        results=[]
        semaphore=asyncio.Semaphore(args.concurrency)
        async def one(case):
            async with semaphore:
                started=time.perf_counter();usage=Usage();token=context.memory_model_callbacks.set([usage])
                uid='eval-'+case['id'];a=uid+'-a';b=uid+'-b'
                result={'id':case['id'],'kind':case['kind']}
                with sessions() as session:
                    session.add(AgentTable(id=uid,name=uid,user_id=uid,logo_url=''))
                    for cid in (a,b):session.add(ConversationTable(conversation_id=cid,user_id=uid,agent_id=uid,name=cid))
                    session.commit()
                try:
                    records=[{'id':case['id']+'-m'+str(i),'seq':i+1,'role':m['role'],'content':m['content'],
                        'completion_status':'completed'} for i,m in enumerate(case.get('messages',[]))]
                    if case['kind']=='compression':
                        messages=[(HumanMessage if r['role']=='user' else AIMessage)(content=r['content'],id=r['id']) for r in records]
                        summary=await context.summarize(model,messages,{},16000)
                        summary['exact_anchors']=context.exact_anchors(messages)
                        text=json.dumps(summary,ensure_ascii=False).replace('\\\\','\\')
                        missing=[term for term in case['expected_exact']+case['expected_terms'] if term not in text]
                        result.update(output=summary,missing=missing,passed=not missing and not any(
                            term in text for term in case['forbidden_completion']),estimated_input=context.input_tokens(messages),
                            summary_tokens=context.tokens(summary))
                    elif case['kind']=='extraction':
                        batch=await worker.extract_candidates(records,{})
                        values=' '.join(canonical({k:getattr(c,k) for k in ("value","entity_key","subject","predicate","conditions")}) for c in batch.candidates)
                        supported=[c for c in batch.candidates if c.evidence_quote and any(
                            r['id'] in c.source_refs and c.evidence_quote in r['content'] for r in records)
                            and not repository.contains_secret(c.value)]
                        missing=[term for term in case['expected_terms'] if term not in values]
                        result.update(output=batch.model_dump(mode='json'),missing=missing,
                            supported=len(supported),predicted=len(batch.candidates),
                            passed=(not batch.candidates if case['expect_empty'] else not missing and len(supported)==len(batch.candidates)))
                    elif case['kind']=='conflict':
                        old=Repo.create(uid,MemoryCreate(**case['old'],conversation_id=a))
                        with sessions() as session:
                            for r in records:
                                session.add(HistoryTable(**r,conversation_id=b,agent_id=uid,turn_id=case['id'],
                                    memory_write_enabled=True,create_time=utcnow()+timedelta(hours=8,seconds=1)))
                            session.commit()
                        background={'fact_catalog':[{key:old[key] for key in (
                            'id','value','predicate','entity_key','subject','conditions','type','cardinality')}]}
                        batch=await worker.extract_candidates(records,background)
                        job_id=Repo.end_activity(uid,b)
                        with sessions() as session:
                            from agentchat.database.models.memory import MemoryJob
                            job=session.get(MemoryJob,job_id);job.status='running';job.lease_token='eval';session.add(job);session.commit();session.refresh(job);job=job.model_dump()
                        MemoryWorker.commit_extract(job,[[c.model_dump(mode='json') for c in batch.candidates]])
                        active=Repo.eligible_items(uid,a,'user')
                        relevant=[r for r in active if r['predicate']==old['predicate']]
                        result.update(output=batch.model_dump(mode='json'),active_values=[r['value'] for r in relevant],
                            passed=len(relevant)==1 and case['expected_value_term'] in relevant[0]['value'])
                    else:
                        item=Repo.create(uid,MemoryCreate(**case['memory'],conversation_id=a))
                        async def unavailable(text):raise RuntimeError('embedding unavailable')
                        index=retrieval.MemoryIndex(embed=embed if embed_status['available'] else unavailable)
                        if embed_status['available']:
                            await index.synchronize({'payload':{'memory_id':item['id'],'version':item['version']}})
                        else:
                            # Empty real Chroma exercises SQL fallback without inventing vectors.
                            index.collection()
                        selected=await index.search(uid,b,'user',case['query'],entity_key=case['task_entity'])
                        hit=any(r['id']==item['id'] for r in selected)
                        result.update(selected=selected,passed=hit==case['expected_relevant'],semantic_evaluated=embed_status['available'])
                except Exception as error:
                    result.update(passed=False,error_type=type(error).__name__)
                finally:
                    context.memory_model_callbacks.reset(token)
                    result.update(elapsed_seconds=round(time.perf_counter()-started,3),model_calls=usage.calls,
                        provider_input_tokens=usage.input,provider_output_tokens=usage.output,usage_missing=usage.missing)
                results.append(result)
                output.with_suffix('.progress.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
                print(json.dumps({k:result[k] for k in ('id','passed','elapsed_seconds')},ensure_ascii=False),flush=True)
        with ExitStack() as stack:
            for module in (repository,retrieval,worker):stack.enter_context(patch.object(module,'session_getter',sessions))
            stack.enter_context(patch.object(ModelManager,'get_chat_model',lambda **kwargs:model))
            await asyncio.gather(*(one(case) for case in cases))
        report={'model':model.model_name,'dataset':'synthetic-v1','case_count':len(results),
            'embedding':embed_status,'results':sorted(results,key=lambda r:r['id']),
            'summary':{kind:{'count':sum(r['kind']==kind for r in results),'passed':sum(r['kind']==kind and r['passed'] for r in results)}
                for kind in ('compression','extraction','conflict','retrieval')},
            'provider_input_tokens':sum(r['provider_input_tokens'] for r in results),
            'provider_output_tokens':sum(r['provider_output_tokens'] for r in results),
            'notes':['字符串必留项评分严格，不等同人工语义评分。','Embedding 不可用时检索仅测试 SQL 降级，不能当作语义检索质量通过。',
                     '未验证网关200K输入和56K输出容量；费用未提供单价，记录真实token。']}
        output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps({k:v for k,v in report.items() if k!='results'},ensure_ascii=False),flush=True)
        await embed_client.close();engine.dispose()
        from chromadb.api.shared_system_client import SharedSystemClient
        for system in list(SharedSystemClient._identifier_to_system.values()):
            system.stop()
        SharedSystemClient.clear_system_cache()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--model');parser.add_argument('--embedding-model');parser.add_argument('--embedding-base-url')
    parser.add_argument('--concurrency',type=int,choices=range(1,5),default=3)
    parser.add_argument('--limit',type=int)
    parser.add_argument('--cases',help='Comma-separated case IDs for focused reruns')
    args=parser.parse_args();asyncio.run(evaluate(args))


if __name__=='__main__':main()
