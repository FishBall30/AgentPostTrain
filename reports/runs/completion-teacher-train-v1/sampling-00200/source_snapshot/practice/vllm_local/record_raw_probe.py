"""Actual four-request raw-token API probe with owned server cleanup."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import json,os,subprocess,time
from pathlib import Path
from urllib import request,error
from prepare import ROOT,save,now,digest

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,required=True);parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--port',type=int,default=18732)
    args=parser.parse_args();output=args.output.resolve();output.mkdir(parents=True,exist_ok=False)
    sources={n:digest(ROOT/n) for n in ('serve_raw.py','raw_api.py','serve_probe.py','record_raw_probe.py','vendor/vllm_launcher.py','vendor/engine_dispatcher.py')}
    for name in sources:
        target=output/'source_snapshot'/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((ROOT/name).read_bytes())
    record={'status':'running','started_at':now(),'source_sha256':sources,'scope':'4 actual raw-token API requests; not Agent task accuracy','calls':[]}
    save(output/'run.json',record)
    env=os.environ.copy();env.update(PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    for key in list(env):
        if key.startswith(('OPENAI_','ANTHROPIC_'))or key in ('HF_TOKEN','HUGGING_FACE_HUB_TOKEN'):env.pop(key,None)
    command=[str(ROOT/'runtime/python.exe'),str(ROOT/'serve_raw.py'),'--model',str(args.model.resolve()),'--manifest',str(args.manifest.resolve()),'--identity-output',str(output/'server_identity.json'),'--port',str(args.port)]
    record['argv']=command;process=None
    opener=request.build_opener(request.ProxyHandler({}));base='http://127.0.0.1:'+str(args.port)
    try:
        with (output/'server.stdout.txt').open('wb')as out,(output/'server.stderr.txt').open('wb')as err:
            process=subprocess.Popen(command,cwd=ROOT,env=env,stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            record['server_pid']=process.pid;start=time.monotonic();identity=None
            while time.monotonic()-start<240:
                if process.poll()is not None:raise RuntimeError('server exited before ready: '+str(process.returncode))
                try:
                    with opener.open(base+'/health',timeout=2)as response:identity=json.load(response)
                    if identity.get('status')=='ready':break
                except (OSError,error.URLError,ValueError):pass
                time.sleep(1)
            if not identity or identity.get('status')!='ready':raise TimeoutError('startup exceeded240s')
            record['identity']=identity;record['startup_seconds']=time.monotonic()-start
            spec=json.loads(args.manifest.read_text(encoding='utf-8'))
            if identity['assets']!={'model_id':spec['model_id'],'revision':spec['revision'],'files_sha256':{x['path']:x['sha256']for x in spec['files']}}:raise ValueError('server assets differ')
            from transformers import AutoTokenizer
            from raw_api import ids_hash
            tokenizer=AutoTokenizer.from_pretrained(str(args.model.resolve()),local_files_only=True,trust_remote_code=False)
            def ask(i):
                payload={'messages':[{'role':'system','content':'只输出一个 JSON 对象，包含编号和一条简短建议，不要解释。'},{'role':'user','content':f'编号 {i}，请给出一条工具调用超时后的处理建议。'}],
                    'temperature':.8,'max_new_tokens':64,'seed':20261211+i}
                ids=tokenizer.apply_chat_template(payload['messages'],tokenize=True,add_generation_prompt=True,return_dict=False)
                req=request.Request(base+'/generate',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
                clock=time.perf_counter()
                try:
                    with request.build_opener(request.ProxyHandler({})).open(req,timeout=120)as response:result=json.load(response)
                except error.HTTPError as exc:
                    failure={'request':payload,'http_status':exc.code,'body':exc.read().decode('utf-8'),'success':False}
                    save(output/f'http-failure-{i}.json',failure)
                    return failure
                if result['prompt_ids_sha256']!=ids_hash(ids) or result['input_tokens']!=len(ids):raise ValueError('prompt token identity differs')
                if result['raw_text']!=tokenizer.decode(result['output_ids'],skip_special_tokens=False):raise ValueError('raw output token identity differs')
                if result['seed']!=payload['seed'] or result['output_tokens']!=len(result['output_ids'])or result['identity_sha256']!=identity['identity_sha256']:raise ValueError('response identity mismatch')
                return {'request':payload,'response':result,'independent_prompt_and_raw_decode_verified':True,'client_seconds':time.perf_counter()-clock,'success':True}
            with ThreadPoolExecutor(max_workers=4)as pool:record['calls']=list(pool.map(ask,range(4)))
            if not all(row['success'] for row in record['calls']):raise RuntimeError('actual HTTP failure; raw bodies preserved')
            record.update(status='completed',exit_code=0)
    except Exception as exc:record.update(status='failed',exit_code=1,error=type(exc).__name__+': '+str(exc))
    finally:
        if process is not None:
            import psutil
            try:
                parent=psutil.Process(process.pid);owned=parent.children(recursive=True)+[parent]
                record['cleanup_owned_pids']=[p.pid for p in owned]
                for item in owned:
                    try:item.terminate()
                    except psutil.NoSuchProcess:pass
                _,alive=psutil.wait_procs(owned,timeout=5)
                for item in alive:
                    try:item.kill()
                    except psutil.NoSuchProcess:pass
            except psutil.NoSuchProcess:pass
            record['server_exit_after_cleanup']=process.wait(timeout=10)
        record.update(finished_at=now(),source_unchanged=all(digest(ROOT/n)==h for n,h in sources.items()))
        if not record['source_unchanged']:record.update(status='failed',exit_code=1,source_error='source changed')
        record['artifact_sha256']={p.relative_to(output).as_posix():digest(p) for p in output.rglob('*')if p.is_file()and p.name!='run.json'}
        save(output/'run.json',record)
    print(json.dumps({'status':record['status'],'calls':len(record['calls']),'output':str(output)}))
    return record['exit_code']

if __name__=='__main__':raise SystemExit(main())
