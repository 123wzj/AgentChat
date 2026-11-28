import asyncio
from typing import Union, List

from openai import AsyncOpenAI, OpenAI


class EmbeddingModel:
    def __init__(self, **kwargs):
        self.model = kwargs.get("model")
        self.api_key = kwargs.get("api_key")
        self.base_url = kwargs.get("base_url")

        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=30,
            max_retries=1,
        )

    def embed(self, query: str):
        responses = self.client.embeddings.create(
            model=self.model,
            input=query,
            encoding_format="float")

        return responses.data[0].embedding

    # 异步处理更多的文本
    async def embed_async(self, query: Union[str, List[str]]):
        if query == []:
            return []
        # A synchronous OpenAI client cannot be awaited. Share a real async
        # client for this batch and close its connections on success or failure.
        async with AsyncOpenAI(api_key=self.api_key, base_url=self.base_url,
                               timeout=30, max_retries=1) as client:
            semaphore = asyncio.Semaphore(5)
            async def process_batch(batch):
                async with semaphore:
                    responses = await client.embeddings.create(model=self.model, input=batch, encoding_format="float")
                    return [item.embedding for item in sorted(responses.data, key=lambda item: item.index)]
            if isinstance(query, str):
                return (await process_batch(query))[0]
            batches = [query[i:i + 10] for i in range(0, len(query), 10)]
            results = await asyncio.gather(*(process_batch(batch) for batch in batches), return_exceptions=True)
            for result in results:
                if isinstance(result, BaseException):
                    raise result
            return [embedding for batch in results for embedding in batch]
