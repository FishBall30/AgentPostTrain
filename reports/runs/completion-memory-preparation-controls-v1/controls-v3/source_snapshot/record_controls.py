import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone

stage = Path(__file__).resolve().parent
root = stage.parents[1]
output = stage / sys.argv[1]
output.mkdir(exist_ok=False)
files = ['src/agentposttrain/frozen_base_preparation.py', 'scripts/train_completion_lf_dpo.py',
         'scripts/train_completion_grpo.py', 'tests/test_frozen_base_preparation.py', 'record_controls.py']
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
before = {name: sha(stage / name) for name in files}
for name in files:
    target = output / 'source_snapshot' / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes((stage / name).read_bytes())
command = [str(root / 'artifacts/environments/completion-py313-training/Scripts/python.exe'), '-X', 'utf8',
           '-m', 'unittest', 'discover', '-s', str(stage / 'tests'), '-p', 'test_frozen_base_preparation.py', '-v']
env = dict(os.environ, CUDA_VISIBLE_DEVICES='-1', PYTHONUTF8='1', PYTHONDONTWRITEBYTECODE='1',
           HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', WANDB_DISABLED='true')
record = {'status': 'running', 'started_at': datetime.now(timezone.utc).isoformat(), 'command': command,
          'scope': 'actual tiny unquantized CPU BF16 preparation / LF loss controls, no GPU model quality result',
          'source_sha256': before}
write = lambda: (output / 'run.json').write_bytes((json.dumps(record, indent=2) + '\n').encode())
write(); tick = time.perf_counter()
optional_command = [sys.executable, '-X', 'utf8', '-m', 'unittest', 'discover', '-s', str(stage / 'tests'), '-p', 'test_frozen_base_preparation.py', '-v']
with (output / 'optional-environment.stdout.txt').open('xb') as out, (output / 'optional-environment.stderr.txt').open('xb') as err:
    optional = subprocess.run(optional_command, cwd=root, env=env, stdout=out, stderr=err, timeout=60)
record['optional_environment_control'] = {'command': optional_command, 'exit_code': optional.returncode,
    'scope': 'base interpreter has no training libraries: expected module skip, not five passed model tests'}
if optional.returncode != 0:
    raise RuntimeError('optional environment discovery failed')
with (output / 'stdout.txt').open('xb') as out, (output / 'stderr.txt').open('xb') as err:
    result = subprocess.run(command, cwd=root, env=env, stdout=out, stderr=err, timeout=600)
record.update(status='completed' if result.returncode == 0 else 'failed', exit_code=result.returncode,
              wall_seconds=time.perf_counter()-tick, finished_at=datetime.now(timezone.utc).isoformat(),
              source_unchanged=all(sha(stage / name)==value for name, value in before.items()),
              stdout_sha256=sha(output / 'stdout.txt'), stderr_sha256=sha(output / 'stderr.txt'))
record['optional_environment_control'].update(stdout_sha256=sha(output/'optional-environment.stdout.txt'),
                                              stderr_sha256=sha(output/'optional-environment.stderr.txt'))
write(); print(json.dumps({k: record[k] for k in ('status', 'exit_code', 'wall_seconds', 'source_unchanged')}))
raise SystemExit(result.returncode)
