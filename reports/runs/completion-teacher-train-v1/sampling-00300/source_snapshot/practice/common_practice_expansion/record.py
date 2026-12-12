"""Capture tests and three independent training processes in a fresh run directory."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value) -> None:
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def sources() -> dict:
    paths = sorted(ROOT.glob('*.py')) + sorted((ROOT / 'tests').glob('*.py'))
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in paths}


def equal(left, right) -> bool:
    import torch
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and left.dtype == right.dtype and left.shape == right.shape and torch.equal(left, right)
    if isinstance(left, dict):
        return isinstance(right, dict) and left.keys() == right.keys() and all(equal(left[k], right[k]) for k in left)
    if isinstance(left, (list, tuple)):
        return type(left) is type(right) and len(left) == len(right) and all(equal(a, b) for a, b in zip(left, right))
    return left == right


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    destination = args.output.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()
    began = time.perf_counter()
    before = sources()
    snapshot = destination / 'source_snapshot'
    snapshot.mkdir()
    for relative in before:
        target = snapshot / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as stream:
            stream.write((ROOT / relative).read_bytes())
    steps = []
    report = {'schema_version': 1, 'status': 'running', 'started_at': started,
              'python': sys.version, 'executable': sys.executable, 'platform': platform.platform(),
              'device': 'cpu', 'source_sha256': before, 'steps': steps,
              'scope': 'Original synthetic numerical exercises; controlled stop after a completed optimizer step, not power-loss recovery.'}
    error = None
    try:
        commands = [
            ('tests', [sys.executable, '-m', 'unittest', 'discover', '-s', str(ROOT / 'tests'), '-v']),
            ('continuous', [sys.executable, str(ROOT / 'resume_training.py'), '--output', str(destination / 'continuous')]),
            ('interrupted', [sys.executable, str(ROOT / 'resume_training.py'), '--output', str(destination / 'interrupted'), '--stop-step', '7']),
            ('resumed', [sys.executable, str(ROOT / 'resume_training.py'), '--output', str(destination / 'resumed'), '--resume', str(destination / 'interrupted' / 'checkpoint.pt')]),
        ]
        for name, command in commands:
            tick = time.perf_counter()
            step_started = datetime.now(timezone.utc).isoformat()
            environment = dict(os.environ)
            environment['PYTHONUTF8'] = '1'
            try:
                result = subprocess.run(command, cwd=ROOT, env=environment, capture_output=True, timeout=180)
                stdout, stderr, code = result.stdout, result.stderr, result.returncode
            except subprocess.TimeoutExpired as exc:
                stdout, stderr, code = exc.stdout or b'', exc.stderr or b'', 124
            (destination / f'{name}.stdout.txt').write_bytes(stdout)
            (destination / f'{name}.stderr.txt').write_bytes(stderr)
            row = {'name': name, 'command': command, 'started_at': step_started,
                   'exit_code': code, 'elapsed_seconds': time.perf_counter() - tick,
                   'stdout_sha256': sha(destination / f'{name}.stdout.txt'),
                   'stderr_sha256': sha(destination / f'{name}.stderr.txt')}
            steps.append(row)
            if name == 'tests':
                match = re.search(rb'Ran (\d+) tests? in', stderr)
                row['tests_run'] = int(match[1]) if match else None
                if code == 0 and not match:
                    raise ValueError('test count could not be read from raw unittest output')
            if code:
                raise RuntimeError(f'{name} returned {code}')
        import torch
        report['torch_version'] = str(torch.__version__)
        control = torch.load(destination / 'continuous' / 'checkpoint.pt', weights_only=True, map_location='cpu')
        resumed = torch.load(destination / 'resumed' / 'checkpoint.pt', weights_only=True, map_location='cpu')
        partial = torch.load(destination / 'interrupted' / 'checkpoint.pt', weights_only=True, map_location='cpu')
        checks = {key: equal(control[key], resumed[key]) for key in control}
        checks['partial_stopped_at_7'] = partial['step'] == 7
        checks['continuous_and_resumed_18'] = control['step'] == resumed['step'] == 18
        checks['continued_weights_changed_from_partial'] = not equal(partial['model'], resumed['model'])
        summaries = {name: json.loads((destination / name / 'summary.json').read_text(encoding='utf-8'))
                     for name in ('continuous', 'interrupted', 'resumed')}
        checks['evaluation_outputs_equal'] = summaries['continuous']['evaluation_logits'] == summaries['resumed']['evaluation_logits']
        report['comparison'] = {'checks': checks, 'all_passed': all(checks.values()),
                                'continuous_eval_loss': summaries['continuous']['evaluation_loss'],
                                'interrupted_eval_loss': summaries['interrupted']['evaluation_loss'],
                                'resumed_eval_loss': summaries['resumed']['evaluation_loss'],
                                'comparison_scope': 'Exact CPU tensor values and trajectory state, not serialization-container byte equality.'}
        if not all(checks.values()):
            raise ValueError('resume equivalence failed')
        report['status'] = 'completed'
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
        report['status'] = 'failed'
        report['error'] = error
    report['source_unchanged'] = before == sources()
    if not report['source_unchanged']:
        report['status'] = 'failed'
        report['error'] = 'source changed during capture'
    report['finished_at'] = datetime.now(timezone.utc).isoformat()
    report['elapsed_seconds'] = time.perf_counter() - began
    report['artifacts_sha256'] = {p.relative_to(destination).as_posix(): sha(p)
                                  for p in sorted(destination.rglob('*')) if p.is_file()}
    report['exit_code'] = 0 if report['status'] == 'completed' else 1
    write_json(destination / 'run.json', report)
    print(json.dumps({'status': report['status'], 'output': str(destination), 'error': report.get('error')}))
    return report['exit_code']


if __name__ == '__main__':
    raise SystemExit(main())
