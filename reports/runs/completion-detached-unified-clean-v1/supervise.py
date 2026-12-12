"""Observe one owned bounded job independently of a transient tool session."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def save(path,value):path.write_bytes((json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode())

def main():
    config_path=Path(sys.argv[1]).resolve()
    config=json.loads(config_path.read_text(encoding='utf8'))
    folder=config_path.parent
    record={'status':'running','started_at':now(),'supervisor_pid':os.getpid(),
            'supervisor_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'launch_config_sha256':hashlib.sha256(config_path.read_bytes()).hexdigest(),**config}
    save(folder/'supervisor.json',record)
    env=dict(os.environ);env.update(PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1')
    for key in list(env):
        if key.startswith(('OPENAI_','ANTHROPIC_')) or key in ('HF_TOKEN','HUGGING_FACE_HUB_TOKEN'):
            env.pop(key,None)
    started=time.monotonic()
    with (folder/'stdout.txt').open('xb') as out,(folder/'stderr.txt').open('xb') as err:
        process=subprocess.Popen(config['command'],cwd=config['cwd'],env=env,stdout=out,stderr=err,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP|subprocess.CREATE_NO_WINDOW)
        record.update(owned_pid=process.pid,child_started_at=now());save(folder/'supervisor.json',record)
        try:
            code=process.wait(timeout=config['timeout_seconds'])
            record['actual_process_exit_code']=code
        except subprocess.TimeoutExpired:
            cleanup=subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],capture_output=True,timeout=30)
            (folder/'timeout_cleanup.stdout.txt').write_bytes(cleanup.stdout)
            (folder/'timeout_cleanup.stderr.txt').write_bytes(cleanup.stderr)
            process.wait(timeout=30);code=124
            record.update(timed_out=True,actual_process_exit_code=process.returncode,timeout_cleanup_exit_code=cleanup.returncode)
    record.update(status='completed' if code==0 else 'failed',finished_at=now(),elapsed_seconds=time.monotonic()-started,
                  stdout_sha256=hashlib.sha256((folder/'stdout.txt').read_bytes()).hexdigest(),
                  stderr_sha256=hashlib.sha256((folder/'stderr.txt').read_bytes()).hexdigest())
    save(folder/'supervisor.json',record)
    return code

if __name__=='__main__':raise SystemExit(main())
