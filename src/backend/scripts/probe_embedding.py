"""Check the configured embedding provider without exposing credentials or user data."""
import argparse
import asyncio
import json
import time
from pathlib import Path


async def probe(args):
    from agentchat.settings import app_settings, init_app_settings
    await init_app_settings(args.config)
    from agentchat.core.models.embedding import EmbeddingModel
    cfg = app_settings.multi_models.embedding
    model = EmbeddingModel(model=cfg.model_name, api_key=cfg.api_key, base_url=cfg.base_url)
    started = time.perf_counter()
    try:
        batch = await model.embed_async(['记忆用于保存用户偏好', '用户喜欢详细的技术解释', '今天的天气晴朗'])
        single = await model.embed_async('测试异步向量接口')
        report = {'available': True, 'model': cfg.model_name, 'batch_count': len(batch),
            'dimensions': [len(v) for v in batch], 'single_dimensions': len(single),
            'elapsed_seconds': round(time.perf_counter()-started, 3)}
    except Exception as error:
        report = {'available': False, 'error_type': type(error).__name__, 'http_status': getattr(error, 'status_code', None)}
    finally:
        model.client.close()
    if args.output:
        Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False))
    return report['available']


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--output')
    raise SystemExit(0 if asyncio.run(probe(parser.parse_args())) else 1)
