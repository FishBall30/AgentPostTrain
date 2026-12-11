"""Own a bounded community-vLLM process and archive actual Agent sampling."""
import argparse
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib import request,error

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from agentposttrain.completion_evidence import now,source_identity,verify_source,write_json
from agentposttrain.model_assets import sha256


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--server-python',type=Path,required=True)
    parser.add_argument('--server-script',type=Path,required=True)
    parser.add_argument('--split',choices=['train','validation','test'],required=True)
    parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--temperature',type=float,default=0.)
    parser.add_argument('--port',type=int,default=18732)
    parser.add_argument('--timeout',type=int,default=14400)
    parser.add_argument('--adapter',type=Path)
    parser.add_argument('--allow-dirty',action='store_true')
    args=parser.parse_args()
    if not 1024<=args.port<=65535 or not 60<=args.timeout<=86400:parser.error('invalid bounded service budget')
    if args.limit<0 or not math.isfinite(args.temperature) or not 0<=args.temperature<=2:parser.error('invalid sampling budget')
    if not args.server_python.is_file() or not args.server_script.is_file():parser.error('actual local service files required')
    server_root=args.server_script.resolve().parent
    source_names=['serve_raw.py','raw_api.py','serve_probe.py','vendor/vllm_launcher.py','vendor/engine_dispatcher.py']
    if any(not (server_root/name).is_file() for name in source_names):parser.error('complete service source snapshot required')
    identity=source_identity(ROOT)
    if not identity['working_tree_clean'] and not args.allow_dirty:parser.error('commit source first')
    folder=args.output.resolve();folder.mkdir(parents=True,exist_ok=False)
    external={name:sha256(server_root/name) for name in source_names}
    for name in source_names:
        target=folder/'server_source'/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((server_root/name).read_bytes())
    record={'status':'running','started_at':now(),**identity,'server_source_sha256':external,
        'server_python':str(args.server_python.resolve()),'server_python_executable_sha256':sha256(args.server_python),
        'scope':'actual local community Windows vLLM multi-turn candidate sampling; not model training',
        'official_linux_deployment':False,'steps':[]}
    write_json(folder/'source_manifest.json',identity['source_manifest'])
    def save():write_json(folder/'run.json',record)
    save();process=None
    env=dict(os.environ);env.update(PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    for key in list(env):
        if key.startswith(('OPENAI_','ANTHROPIC_')) or key in ('HF_TOKEN','HUGGING_FACE_HUB_TOKEN'):env.pop(key,None)
    def terminate_owned(proc,label):
        if proc is None or proc.poll() is not None:return
        result=subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],capture_output=True,timeout=30)
        (folder/(label+'.stdout.txt')).write_bytes(result.stdout);(folder/(label+'.stderr.txt')).write_bytes(result.stderr)
        record[label]={'pid':proc.pid,'exit_code':result.returncode,'at':now()}
        proc.wait(timeout=30)
    try:
        with socket.socket() as check:check.bind(('127.0.0.1',args.port))
        command=[str(args.server_python.resolve()),'-X','utf8',str(args.server_script.resolve()),
                 '--model',str(ROOT/'artifacts/models/qwen7b'),'--manifest',str(ROOT/'data/manifests/completion_qwen7b.json'),
                 '--identity-output',str(folder/'server_identity.json'),'--port',str(args.port)]
        if args.adapter:command+=['--adapter',str(args.adapter.resolve())]
        record['server_command']=command
        with (folder/'server.stdout.txt').open('xb') as out,(folder/'server.stderr.txt').open('xb') as err:
            process=subprocess.Popen(command,cwd=server_root,env=env,stdout=out,stderr=err,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP|subprocess.CREATE_NO_WINDOW)
            record['server_pid']=process.pid;save();start=time.monotonic();ready=False
            opener=request.build_opener(request.ProxyHandler({}))
            while time.monotonic()-start<300:
                if process.poll() is not None:raise RuntimeError('owned server exited before readiness')
                try:
                    with opener.open(f'http://127.0.0.1:{args.port}/health',timeout=2) as response:health=json.load(response)
                    if health.get('status')=='ready':ready=True;break
                except error.HTTPError as exc:exc.close()
                except (OSError,error.URLError,ValueError):pass
                time.sleep(1)
            if not ready:raise TimeoutError('server readiness budget exceeded')
            record['startup_seconds']=time.monotonic()-start;record['server_identity']=health;save()
            if health['source_sha256']!=external:raise ValueError('actual service code differs from archived snapshot')
            child=[sys.executable,'-X','utf8','scripts/sample_completion.py','--backend','vllm',
                   '--endpoint',f'http://127.0.0.1:{args.port}','--split',args.split,'--limit',str(args.limit),
                   '--batch-size','4','--temperature',str(args.temperature),'--output',str(folder/'sampling'),'--allow-dirty']
            if args.adapter:child+=['--adapter',str(args.adapter.resolve())]
            step={'name':'sampling','command':child,'started_at':now()};record['steps'].append(step);save()
            with (folder/'sampling.stdout.txt').open('xb') as cout,(folder/'sampling.stderr.txt').open('xb') as cerr:
                client=subprocess.Popen(child,cwd=ROOT,env=env,stdout=cout,stderr=cerr,creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
                try:code=client.wait(timeout=args.timeout)
                except subprocess.TimeoutExpired:terminate_owned(client,'client_timeout_cleanup');code=124
            step.update(exit_code=code,finished_at=now());save()
            if code:raise RuntimeError('actual sampling failed; retain partial batches and raw streams')
            child_record=json.loads((folder/'sampling/run.json').read_text(encoding='utf-8'))
            if child_record.get('status')!='completed' or not child_record.get('source_unchanged'):raise ValueError('sampling run incomplete/changed')
            record.update(status='completed',exit_code=0,sampling_run_sha256=sha256(folder/'sampling/run.json'))
    except Exception as exc:
        record.update(status='failed',exit_code=1,error_type=type(exc).__name__,error=str(exc))
    finally:
        try:terminate_owned(process,'server_cleanup')
        except Exception as exc:record.update(status='failed',exit_code=1,cleanup_error=type(exc).__name__)
        record['server_exit_code']=process.returncode if process else None
        record['server_source_unchanged']=all(sha256(server_root/name)==value for name,value in external.items())
        record['source_unchanged']=verify_source(ROOT,identity['source_manifest'])
        if not record['source_unchanged'] or not record['server_source_unchanged']:
            record.update(status='failed',exit_code=1,source_error='source changed during actual sampling')
        record['finished_at']=now()
        record['artifacts_sha256']={p.relative_to(folder).as_posix():sha256(p) for p in folder.rglob('*') if p.is_file() and p!=folder/'run.json'}
        save()
    print({'status':record['status'],'path':str(folder/'run.json')})
    return record['exit_code']


if __name__=='__main__':raise SystemExit(main())
