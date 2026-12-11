"""Actual four-shard download driver; no model inference or training."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[4]
FOLDER = Path(__file__).resolve().parent
def now(): return datetime.now(timezone.utc).isoformat()
def sha(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        while chunk := stream.read(4 * 1024 * 1024): result.update(chunk)
    return result.hexdigest()

record = {'status': 'running', 'started_at': now(), 'driver_sha256': sha(Path(__file__)),
          'download_script_sha256': sha(ROOT/'scripts/download_day5_ranges.py'), 'steps': [],
          'purpose': 'Resume verified shard-3 chunks after preserved first-run failure, then download shard 4; CPU only', 'previous_driver_sha256': sha(ROOT/'reports/runs/completion-bootstrap/model-download-v1/run.json')}
def save(): (FOLDER/'run.json').write_text(json.dumps(record, indent=2)+'\n', encoding='utf-8')
save()
try:
    for index in range(3, 5):
        name = 'qwen7b-'+str(index)
        command = [sys.executable, str(ROOT/'scripts/download_day5_ranges.py'), '--asset', name,
                   '--deadline-seconds', '10800', '--output', str(FOLDER/name)]
        if index == 3:
            command += ['--resume-run', str(ROOT/'reports/runs/completion-bootstrap/model-download-v1/qwen7b-3/run.json')]
        step = {'name': name, 'command': command, 'started_at': now()}
        record['steps'].append(step); save()
        with (FOLDER/(name+'.stdout.txt')).open('xb') as out, (FOLDER/(name+'.stderr.txt')).open('xb') as err:
            result = subprocess.run(command, cwd=ROOT, stdout=out, stderr=err)
        step.update(exit_code=result.returncode, finished_at=now(),
                    stdout_sha256=sha(FOLDER/(name+'.stdout.txt')), stderr_sha256=sha(FOLDER/(name+'.stderr.txt')))
        save()
        if result.returncode: raise RuntimeError(name+' download failed; keep all attempts')
    record.update(status='completed', exit_code=0)
except Exception as exc:
    record.update(status='failed', exit_code=1, error_type=type(exc).__name__)
finally:
    record['finished_at'] = now(); save()
print(json.dumps({'status':record['status'], 'path':str(FOLDER/'run.json')}))
raise SystemExit(record['exit_code'])
