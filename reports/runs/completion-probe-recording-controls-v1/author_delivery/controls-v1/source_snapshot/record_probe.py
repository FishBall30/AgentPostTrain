"""Record actual loopback inference with bounded startup and owned-process cleanup."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import hashlib
import importlib.metadata
import json
import math
import os
import platform
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib import request,error

ROOT=Path(__file__).resolve().parent


def now():return datetime.now(timezone.utc).isoformat()
def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def save(path,data):path.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')


def save_new(path,data):
    """Reserve unique request evidence; never replace an earlier attempt."""
    with path.open('x',encoding='utf-8') as stream:
        stream.write(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


def ask(index,*,base,output,phase,opener_factory=None):
    """Persist each actual HTTP body before parsing; safe across phase threads."""
    if phase not in ('warmup','concurrency-1','concurrency-4') or type(index) is not int:
        raise ValueError('explicit probe phase and integer request index required')
    if (phase=='warmup' and index!=-1) or (phase!='warmup' and not 0<=index<16):
        raise ValueError('fixed warmup or sixteen-request phase index required')
    folder=output/'requests'/phase
    folder.mkdir(parents=True,exist_ok=True)
    stem=f'request-{index:03d}'
    request_path=folder/(stem+'.request.json')
    raw_path=folder/(stem+'.response.bin')
    receipt_path=folder/(stem+'.receipt.json')
    prompt=f'编号 {index}。请用简短中文说明：工具调用出现超时后，为什么要先确认是否已经提交，而不能立即换一个幂等键重试？'
    payload={'model':'portfolio-local-qwen','messages':[{'role':'user','content':prompt}],
        'temperature':0,'max_tokens':64,'stream':False}
    identity={'phase':phase,'index':index,'request':payload,'started_at':now()}
    # Reservation is outside the request timing window and precedes HTTP I/O.
    save_new(request_path,identity)
    receipt={**identity,'status':'failed','http_status':None,
        'request_path':request_path.relative_to(output).as_posix(),
        'response_raw_path':None,'response_raw_sha256':None,
        'latency_scope':'request construction through HTTP body read or request failure; excludes JSON parsing and evidence writes'}
    raw=None;latency=None;stage='http_request';http_failure=None
    began=time.perf_counter()
    try:
        req=request.Request(base+'/v1/chat/completions',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
        opener=opener_factory() if opener_factory is not None else request.build_opener(request.ProxyHandler({}))
        try:
            with opener.open(req,timeout=90) as response:
                receipt['http_status']=response.status
                raw=response.read()
        except error.HTTPError as exc:
            receipt['http_status']=exc.code
            with exc:raw=exc.read()
            http_failure=exc
        # Capture before any raw/receipt persistence or JSON parsing.
        latency=time.perf_counter()-began
        stage='raw_response_persistence'
        with raw_path.open('xb') as stream:
            stream.write(raw)
        receipt.update(response_raw_path=raw_path.relative_to(output).as_posix(),
            response_raw_sha256=hashlib.sha256(raw).hexdigest(),response_raw_bytes=len(raw))
        if http_failure is not None:
            stage='http_status'
            raise http_failure
        stage='json_parse'
        result=json.loads(raw)
        stage='response_validation'
        if not result.get('choices') or type(result.get('usage',{}).get('completion_tokens')) is not int:
            raise ValueError('missing actual completion or token usage')
        receipt.update(status='completed',response=result,usage=result['usage'])
    except Exception as exc:
        if latency is None:latency=time.perf_counter()-began
        receipt.update(error={'type':type(exc).__name__,'message':str(exc)},failure_stage=stage,
            latency_seconds=latency,finished_at=now())
        save_new(receipt_path,receipt)
        raise
    receipt.update(latency_seconds=latency,finished_at=now())
    save_new(receipt_path,receipt)
    return {'index':index,'phase':phase,'request':payload,'response':result,'latency_seconds':latency,
        'response_raw_path':receipt['response_raw_path'],'response_raw_sha256':receipt['response_raw_sha256'],
        'receipt_path':receipt_path.relative_to(output).as_posix()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--port',type=int,default=18731)
    parser.add_argument('--startup-seconds',type=int,default=240)
    parser.add_argument('--adapter',type=Path)
    parser.add_argument('--quantization',choices=('none','bitsandbytes'),default='none')
    parser.add_argument('--dtype',choices=('float16','bfloat16'),default='float16')
    parser.add_argument('--memory',type=float,default=.5)
    parser.add_argument('--context',type=int,default=2048)
    args=parser.parse_args()
    if not 30<=args.startup_seconds<=600:parser.error('startup budget 30..600 seconds')
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=False)
    model=args.model.resolve()
    files=[ROOT/'serve_probe.py',ROOT/'record_probe.py',ROOT/'vendor/vllm_launcher.py',ROOT/'vendor/engine_dispatcher.py']
    source={p.relative_to(ROOT).as_posix():sha(p) for p in files}
    for p in files:
        target=output/'source_snapshot'/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(p.read_bytes())
    # Weight hashing is deliberate and occurs before the timing window.
    weights=sorted(model.glob('*.safetensors'))
    if not weights:raise ValueError('local safetensors required')
    model_files=sorted({*weights,*(p for p in model.iterdir() if p.is_file() and p.suffix in ('.json','.txt','.jinja'))})
    inputs={p.name:sha(p) for p in model_files}
    adapter_inputs={name:sha(args.adapter/name) for name in ('adapter_config.json','adapter_model.safetensors')} if args.adapter else {}
    record={'status':'running','started_at':now(),'model_directory':str(model),'input_sha256':inputs,
        'source_sha256':source,'community_windows_vllm':True,'official_linux_deployment':False,
        'scope':'bounded local API/runtime probe; not Agent task-success evaluation',
        'environment':{name:importlib.metadata.version(name) for name in ('torch','vllm','transformers','triton-windows')},
        'prefix_caching':False,'quantization':args.quantization,'adapter':str(args.adapter.resolve()) if args.adapter else None,'dtype':args.dtype,
        'adapter_sha256':adapter_inputs,'memory_fraction':args.memory,'max_context':args.context,
        'startup_budget_seconds':args.startup_seconds,'responses':[],
        'request_evidence_policy':{'formal_requests_planned':32,'warmup_requests_planned':1,
            'per_request':'unique phase/index request, raw HTTP body before JSON parsing, terminal receipt',
            'request_latency':'request construction through HTTP body read or request failure; excludes JSON parsing and evidence writes',
            'batch_wall':'includes request reservations, HTTP, JSON parsing, evidence writes and thread-pool overhead'}}
    record['environment'].update(python=sys.version,platform=platform.platform())
    for name in ('bitsandbytes','vllm-bnb-plugin'):
        try:record['environment'][name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:record['environment'][name]=None
    hardware=subprocess.run(['nvidia-smi','--query-gpu=name,driver_version,memory.total,memory.used,memory.free','--format=csv,noheader'],capture_output=True,text=True,timeout=15,check=False)
    record['gpu_before_launch']={'exit_code':hardware.returncode,'stdout':hardware.stdout,'stderr':hardware.stderr,
        'scope':'single pre-launch reading; not peak GPU memory'}
    save(output/'run.json',record)
    # Binding is only a preflight. The process must actually launch its own listener.
    with socket.socket() as sock:sock.bind(('127.0.0.1',args.port))
    env=os.environ.copy()
    env['PYTHONUTF8']='1'
    env['PYTHONDONTWRITEBYTECODE']='1'
    for key in list(env):
        if key.startswith(('OPENAI_','ANTHROPIC_')) or key in ('HF_TOKEN','HUGGING_FACE_HUB_TOKEN'):
            env.pop(key,None)
    command=[str(ROOT/'runtime/python.exe'),str(ROOT/'serve_probe.py'),'--model',str(model),'--port',str(args.port),
        '--quantization',args.quantization,'--dtype',args.dtype,'--memory',str(args.memory),'--context',str(args.context)]
    if args.adapter:command+=['--adapter',str(args.adapter.resolve())]
    record['argv']=command
    process=None
    opener=request.build_opener(request.ProxyHandler({}))
    base=f'http://127.0.0.1:{args.port}'
    try:
        with (output/'server.stdout.txt').open('wb') as out,(output/'server.stderr.txt').open('wb') as err:
            process=subprocess.Popen(command,cwd=ROOT,env=env,stdout=out,stderr=err,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            record['server_pid']=process.pid
            started=time.monotonic();ready=False
            while time.monotonic()-started<args.startup_seconds:
                if process.poll() is not None:raise RuntimeError(f'server exited before readiness: {process.returncode}')
                try:
                    with opener.open(base+'/v1/models',timeout=2) as response:
                        models=json.load(response)
                    if models.get('data'):
                        record['models_response']=models;ready=True;break
                except (OSError,error.URLError,ValueError):pass
                time.sleep(1)
            record['startup_seconds']=time.monotonic()-started
            if not ready:raise TimeoutError('server startup budget exceeded')
            if args.adapter and 'EXPLICIT_ADAPTER_PRELOADED_AND_BOUND_TO_ALL_REQUESTS' not in (output/'server.stdout.txt').read_text(encoding='utf-8'):
                raise RuntimeError('adapter service readiness marker missing')
            record['warmup']=ask(-1,base=base,output=output,phase='warmup')
            save(output/'run.json',record)
            for concurrency in (1,4):
                began=time.perf_counter()
                with ThreadPoolExecutor(max_workers=concurrency) as pool:
                    responses=list(pool.map(lambda index:ask(index,base=base,output=output,phase=f'concurrency-{concurrency}'),range(16)))
                elapsed=time.perf_counter()-began
                values=sorted(r['latency_seconds'] for r in responses)
                record['responses'].append({'concurrency':concurrency,'requests':16,'wall_seconds':elapsed,
                    'completion_tokens':sum(r['response']['usage']['completion_tokens'] for r in responses),
                    'output_tokens_per_second':sum(r['response']['usage']['completion_tokens'] for r in responses)/elapsed,
                    'p50_seconds':(values[7]+values[8])/2,'p99_nearest_rank_seconds':values[math.ceil(.99*len(values))-1],
                    'p99_note':'16 samples only: nearest-rank P99 equals maximum; not production tail-latency evidence',
                    'raw_responses':responses})
                save(output/'run.json',record)
            record['status']='completed'
    except Exception as exc:
        record.update(status='failed',error={'type':type(exc).__name__,'message':str(exc)})
    finally:
        if process is not None:
            # Only this Popen process and its current descendants are owned here.
            import psutil
            try:
                parent=psutil.Process(process.pid)
                children=parent.children(recursive=True)
                record['cleanup_owned_pids']=[p.pid for p in children]+[parent.pid]
                for child in children:
                    try:child.terminate()
                    except psutil.NoSuchProcess:pass
                try:parent.terminate()
                except psutil.NoSuchProcess:pass
                _,alive=psutil.wait_procs(children+[parent],timeout=5)
                for child in alive:
                    try:child.kill()
                    except psutil.NoSuchProcess:pass
            except psutil.NoSuchProcess:pass
            try:record['server_exit_code_after_cleanup']=process.wait(timeout=5)
            except subprocess.TimeoutExpired:record['server_exit_code_after_cleanup']=None
        record.update(finished_at=now(),source_unchanged=all(sha(ROOT/n)==h for n,h in source.items()),
            model_inputs_unchanged=all(sha(model/n)==h for n,h in inputs.items()),
            adapter_inputs_unchanged=all(sha(args.adapter/n)==h for n,h in adapter_inputs.items()))
        if not record['model_inputs_unchanged']:record.update(status='failed',error={'type':'InputChanged','message':'model input hash changed during probe'})
        if not record['adapter_inputs_unchanged']:record.update(status='failed',error={'type':'InputChanged','message':'adapter input hash changed during probe'})
        record['request_evidence_counts']={
            'requests_started':len(list((output/'requests').glob('*/*.request.json'))),
            'raw_http_responses':len(list((output/'requests').glob('*/*.response.bin'))),
            'terminal_receipts':len(list((output/'requests').glob('*/*.receipt.json')))}
        record['artifact_sha256']={p.relative_to(output).as_posix():sha(p) for p in output.rglob('*') if p.is_file() and p.name!='run.json'}
        save(output/'run.json',record)
    print(json.dumps({k:record[k] for k in ('status','started_at','finished_at','source_unchanged')},ensure_ascii=False))
    return 0 if record['status']=='completed' and record['source_unchanged'] else 1


if __name__=='__main__':raise SystemExit(main())
