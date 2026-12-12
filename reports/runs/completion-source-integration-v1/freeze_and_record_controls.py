"""Snapshot exact integration inputs and run CPU controls; no model inference."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

stage = Path(__file__).resolve().parent
root = stage.parents[1]
folder = stage / 'controls-v2'
folder.mkdir(exist_ok=False)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
manifest = {}
for directory in ('src', 'scripts', 'tests', 'data', 'docs', 'requirements'):
    for path in (stage / directory).rglob('*'):
        if path.is_file() and '__pycache__' not in path.parts and path.suffix != '.pyc':
            name = path.relative_to(stage).as_posix()
            manifest[name] = sha(path)
            target = folder / 'source_snapshot' / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
command = [str(root / 'artifacts/environments/completion-py313-training/Scripts/python.exe'), '-X', 'utf8', '-B',
           '-m', 'unittest', 'discover', '-s', str(stage / 'tests'), '-p', 'test_*.py', '-v']
record = {'status': 'running', 'started_at': datetime.now(timezone.utc).isoformat(), 'command': command,
          'scope': 'CPU implementation and tokenizer/replay controls; no model inference, no GPU optimizer update',
          'source_manifest': manifest}
def save(): (folder / 'run.json').write_text(json.dumps(record, ensure_ascii=False, indent=2)+'\n', encoding='utf8')
save()
env=dict(os.environ);env.update(PYTHONUTF8='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1')
start=time.monotonic()
with (folder/'stdout.txt').open('xb') as out, (folder/'stderr.txt').open('xb') as err:
    result=subprocess.run(command,cwd=root,env=env,stdout=out,stderr=err,timeout=180)
record.update(status='completed' if result.returncode==0 else 'failed',exit_code=result.returncode,
              finished_at=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-start,
              stdout_sha256=sha(folder/'stdout.txt'),stderr_sha256=sha(folder/'stderr.txt'),
              source_unchanged=all(sha(stage/name)==value for name,value in manifest.items()))
save()
print(json.dumps({k:v for k,v in record.items() if k!='source_manifest'},ensure_ascii=False))
raise SystemExit(result.returncode)
