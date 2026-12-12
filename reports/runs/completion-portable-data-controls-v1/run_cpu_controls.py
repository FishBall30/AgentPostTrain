"""Bounded author controls for the staged portable SFT component."""
import ast
import contextlib
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

STAGE = Path(__file__).resolve().parent
REPO = STAGE.parents[1]
OUT = STAGE / 'controls-v1'
FILES = ['src/agentposttrain/portable_sft_data.py', 'scripts/materialize_completion_sft.py',
         'scripts/train_completion_sft.py', 'scripts/profile_completion_sft.py',
         'tests/test_portable_sft_data.py', 'run_cpu_controls.py']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(exist_ok=False)
    tmp = OUT / 'tmp'; tmp.mkdir()
    tempfile.tempdir = str(tmp)
    os.environ.update(CUDA_VISIBLE_DEVICES='-1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      PYTHONDONTWRITEBYTECODE='1', HF_DATASETS_DISABLE_PROGRESS_BARS='1',
                      TMP=str(tmp), TEMP=str(tmp))
    before = {name: digest(STAGE / name) for name in FILES}
    for name in FILES: ast.parse((STAGE / name).read_text(encoding='utf-8'), filename=name)
    tick = time.perf_counter()
    with (OUT / 'stdout.txt').open('w', encoding='utf-8') as stdout, (OUT / 'stderr.txt').open('w', encoding='utf-8') as stderr:
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            suite = unittest.defaultTestLoader.discover(str(STAGE / 'tests'), pattern='test_portable_sft_data.py')
            result = unittest.TextTestRunner(stream=stderr, verbosity=2).run(suite)
    torch = sys.modules.get('torch')
    cuda_initialized = bool(torch.cuda.is_initialized()) if torch else False
    commands = []
    actual = [sys.executable, '-B', 'artifacts/completion-portable-data-work/scripts/materialize_completion_sft.py',
              '--data-run', 'reports/runs/completion-unified-clean-v2/completion-unified-clean-v2-execution',
              '--output', 'artifacts/completion-portable-data-work/actual-reconstruction-v1']
    for label, command in [('actual-reconstruction', actual), *[(Path(name).stem + '-help',
            [sys.executable, '-B', 'artifacts/completion-portable-data-work/' + name, '--help'])
            for name in ('scripts/train_completion_sft.py', 'scripts/profile_completion_sft.py')]]:
        with (OUT / f'{label}.stdout.txt').open('w', encoding='utf-8') as stdout, (OUT / f'{label}.stderr.txt').open('w', encoding='utf-8') as stderr:
            completed = subprocess.run(command, cwd=REPO, stdout=stdout, stderr=stderr, env=os.environ.copy())
        commands.append({'label': label, 'argv': command, 'cwd': str(REPO), 'exit_code': completed.returncode})
    after = {name: digest(STAGE / name) for name in FILES}
    good = result.wasSuccessful() and result.testsRun == 7 and not result.skipped and before == after and not cuda_initialized and all(c['exit_code'] == 0 for c in commands)
    record = {'status': 'completed' if good else 'failed', 'exit_code': 0 if good else 1,
              'scope': 'Author CPU serialization and path/config contract controls; no GPU/resource probe or training.',
              'tests_run': result.testsRun, 'failures': len(result.failures), 'errors': len(result.errors),
              'skipped': len(result.skipped), 'seconds': time.perf_counter() - tick,
              'cuda_visible_devices': os.environ['CUDA_VISIBLE_DEVICES'], 'cuda_initialized_after_tests': cuda_initialized,
              'source_manifest': before, 'source_unchanged': before == after, 'commands': commands}
    (OUT / 'run.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: record[k] for k in ('status', 'tests_run', 'failures', 'errors', 'seconds', 'cuda_initialized_after_tests')}))
    return record['exit_code']


if __name__ == '__main__':
    raise SystemExit(main())
