"""Browser + real API smoke test against disposable SQLite; no model calls.

Requires Node, playwright-core and Chrome. Run from src/backend.
All servers are bound to localhost and stopped on exit. No application data is used.
"""
import argparse
import json
import os
import secrets
import subprocess
import sys
import time
from pathlib import Path

import httpx
import yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='../../docs/evaluations/memory-browser-2026-11-28.json')
    parser.add_argument('--playwright-module', default='playwright-core', help='Installed module name or absolute directory')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    backend = root/'src/backend'
    work = root/'.runtime'/('memory-browser-'+secrets.token_hex(4))
    work.mkdir(parents=True)
    config = work/'config.yaml'
    config.write_text(yaml.safe_dump({
        'simple_mode':True,
        'multi_models':{'chat_model':{'api_key':'synthetic-browser-test','base_url':'https://example.invalid/v1'}},
        'database':{'url':'sqlite:///'+(work/'test.db').as_posix()},
        'storage':{'mode':'local','local':{'path':str(work/'uploads')}},
        'memory':{'enabled':False,'result_path':str(work/'results'),'vector_path':str(work/'index')},
        'whitelist_paths':['/api/v1/user/register','/api/v1/user/login','/health'],
    }),encoding='utf-8')
    env={**os.environ,'AGENTCHAT_CONFIG':str(config),'AUTHJWT_SECRET_KEY':secrets.token_urlsafe(48),
        'VITE_API_BASE_URL':'http://127.0.0.1:17860'}
    code='import asyncio; from agentchat.settings import init_app_settings; asyncio.run(init_app_settings()); from agentchat.main import app; import uvicorn; uvicorn.run(app,host="127.0.0.1",port=17860,log_level="warning")'
    processes=[]; handles=[]; checks=[]; report={'passed':False,'checks':checks}
    try:
        for name,command,cwd in [
            ('backend',[sys.executable,'-c',code],backend),
            ('frontend',['node',str(root/'src/frontend/node_modules/vite/bin/vite.js'),'--host','127.0.0.1','--port','18091','--strictPort'],root/'src/frontend'),
        ]:
            handle=(work/(name+'.log')).open('w',encoding='utf-8');handles.append(handle)
            processes.append(subprocess.Popen(command,cwd=cwd,env=env,stdout=handle,stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0))
        with httpx.Client(base_url='http://127.0.0.1:17860',timeout=10) as api:
            deadline=time.monotonic()+60
            while True:
                if any(p.poll() is not None for p in processes):
                    raise RuntimeError('Test server failed; see private runtime logs: '+str(work))
                try:
                    if api.get('/health').status_code==200 and httpx.get('http://127.0.0.1:18091').status_code==200:break
                except httpx.HTTPError:pass
                if time.monotonic()>deadline:raise TimeoutError('Test servers did not start')
                time.sleep(.3)
            password=secrets.token_urlsafe(20)
            assert api.post('/api/v1/user/register',json={'user_name':'memory_browser_test','user_email':'test@example.invalid','user_password':password}).json()['status_code']==200
            login=api.post('/api/v1/user/login',json={'user_name':'memory_browser_test','user_password':password}).json()['data']
            checks.append('real_registration_and_login')
            api.headers['Authorization']='Bearer '+login['access_token']
            result=subprocess.run(['node',str(backend/'scripts/memory_browser.mjs'),args.playwright_module],
                input=json.dumps({'token':login['access_token'],'user_id':login['user_id'],'work':str(work)}),
                text=True,encoding='utf-8',capture_output=True,timeout=180,cwd=root/'src/frontend')
            report=json.loads(result.stdout)
            report['checks']=['real_registration_and_login',*report['checks']]
            if result.returncode:raise RuntimeError('Browser checks failed; see report and private runtime screenshot')
    except Exception as error:
        report={**report,'passed':False,'error_type':type(error).__name__}
        raise
    finally:
        output=Path(args.output).resolve();output.parent.mkdir(parents=True,exist_ok=True)
        output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps(report,ensure_ascii=False))
        for process in processes:
            process.terminate()
        for process in processes:
            try:process.wait(timeout=10)
            except subprocess.TimeoutExpired:process.kill();process.wait()
        for handle in handles:handle.close()


if __name__=='__main__':main()
