"""Batching uses the async SDK and closes it even when a request fails."""
import asyncio
from types import SimpleNamespace

import pytest

from agentchat.core.models import embedding


@pytest.mark.parametrize('query', ['one', [], [str(i) for i in range(23)]])
def test_async_embeddings_batch_order_and_client_lifecycle(monkeypatch,query):
    instances=[]
    class Client:
        def __init__(self,**kw):
            self.calls=[];self.closed=False;self.embeddings=self;instances.append(self)
        async def __aenter__(self):return self
        async def __aexit__(self,*args):self.closed=True
        async def create(self,*,input,**kw):
            self.calls.append(input)
            values=[input] if isinstance(input,str) else input
            return SimpleNamespace(data=[SimpleNamespace(index=i,embedding=[value]) for i,value in reversed(list(enumerate(values)))])
    monkeypatch.setattr(embedding,'AsyncOpenAI',Client)
    model=embedding.EmbeddingModel(model='test',api_key='synthetic-test',base_url='https://example.invalid/v1')
    result=asyncio.run(model.embed_async(query))
    if query==[]:
        assert result==[] and instances==[]
    else:
        assert result==(['one'] if isinstance(query,str) else [[v] for v in query])
        assert instances[0].closed and len(instances[0].calls)==(1 if isinstance(query,str) else 3)


def test_batch_failure_waits_for_remaining_requests_before_closing(monkeypatch):
    state={'active':0,'completed':0}
    class Client:
        def __init__(self,**kw):self.embeddings=self
        async def __aenter__(self):return self
        async def __aexit__(self,*args):assert state['active']==0
        async def create(self,*,input,**kw):
            state['active']+=1
            try:
                if input[0]=='0':raise RuntimeError('synthetic provider error')
                await asyncio.sleep(.01)
                state['completed']+=1
                return SimpleNamespace(data=[SimpleNamespace(index=i,embedding=[v]) for i,v in enumerate(input)])
            finally:state['active']-=1
    monkeypatch.setattr(embedding,'AsyncOpenAI',Client)
    model=embedding.EmbeddingModel(model='test',api_key='synthetic-test',base_url='https://example.invalid/v1')
    with pytest.raises(RuntimeError):asyncio.run(model.embed_async([str(i) for i in range(21)]))
    assert state['completed']==2
