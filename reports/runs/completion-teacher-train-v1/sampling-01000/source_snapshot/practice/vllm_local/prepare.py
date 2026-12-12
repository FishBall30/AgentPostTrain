"""Prepare a separate native Windows community vLLM environment; never uses GPU.

Official CPython NuGet, PyPA bootstrap and release wheels are SHA-256 pinned.
No vendor installer, driver change, system PATH edit or shell script is run.
Each invocation creates new raw command logs. Download parts are resumable.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import ssl
import subprocess
import sys
import time
import urllib.request
import zipfile
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent
CA = Path('C:/Program Files/Git/ucrt64/etc/ssl/certs/ca-bundle.crt')
ASSETS = [
    ('python.3.13.14.nupkg', 'https://api.nuget.org/v3-flatcontainer/python/3.13.14/python.3.13.14.nupkg',
     14345376, '9ac15cfa6cab1115c83d48f2af55c554efa4d1bb044bbc4ab1c9d17ad426e16c'),
    ('get-pip.py', 'https://raw.githubusercontent.com/pypa/get-pip/5e84c8360eaf92009551b3eec69d734137f31cec/public/get-pip.py',
     2226848, 'a341e1a43e38001c551a1508a73ff23636a11970b61d901d9a1cad2a18f57055'),
    ('vllm-0.34.0-cp313-cp313-win_amd64.whl',
     'https://github.com/aivrar/vllm-windows-build/releases/download/v0.34.0-win-cu130/vllm-0.34.0-cp313-cp313-win_amd64.whl',
     163637104, 'd50542112c9a9872664cc07870d73ee7ee1d11d8690c1213ba77d35f1141a555'),
    ('multi_turboquant-0.1.0-py3-none-any.whl',
     'https://github.com/aivrar/vllm-windows-build/releases/download/v0.34.0-win-cu130/multi_turboquant-0.1.0-py3-none-any.whl',
     136429, '5b310e05904b588539d9a8e3374dfa6c160f025f9c2099ba5c7877c79b2fa149'),
]


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def download(asset, directory, events):
    name, url, size, sha = asset
    target = directory / name
    if target.exists():
        if target.stat().st_size != size or digest(target) != sha:
            raise ValueError('Existing asset failed integrity: ' + name)
        events.append({'asset': name, 'action': 'verified_existing', 'at': now(), 'sha256': sha})
        return target
    if size > 10_000_000:
        import range_fetch
        # Reuse the tested independent-chunk path; never reuse the unknown .part.
        range_fetch.ASSETS = {name: {'url': url, 'size_bytes': size, 'sha256': sha,
            'target': target.relative_to(ROOT).as_posix(),
            'hash_source': 'https://download.pytorch.org/whl/cu130/torch/' if name.startswith('torch-') else 'https://github.com/aivrar/vllm-windows-build/blob/v0.34.0-win-cu130/install.bat'}}
        old_args = sys.argv
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        chunk_log = ROOT / 'runs' / (stamp + '-range-' + name)
        try:
            sys.argv = [str(ROOT / 'range_fetch.py'), '--asset', name, '--output', str(chunk_log), '--deadline-seconds', '900']
            compatible = []
            for prior in (ROOT / 'runs').glob('*-range-*/run.json'):
                value = json.loads(prior.read_text(encoding='utf-8'))
                spec = value.get('specification', {})
                if (value.get('status') in ('failed','interrupted') and value.get('asset') == name
                    and value.get('chunk_bytes') == range_fetch.CHUNK_BYTES and spec.get('sha256') == sha
                    and spec.get('size_bytes') == size):
                    compatible.append((sum(c.get('bytes_written',0) for c in value.get('chunks',[])),prior))
            if compatible:
                _, previous = max(compatible,key=lambda item:item[0])
                sys.argv.extend(['--resume-run',str(previous)])
            code = range_fetch.main()
        finally:
            sys.argv = old_args
        events.append({'asset': name, 'action': 'verified_range_download', 'at': now(),
                       'exit_code': code, 'record': str(chunk_log / 'run.json'),
                       'range_helper_sha256': digest(ROOT / 'range_fetch.py')})
        if code:
            raise RuntimeError('Range download failed; original chunk evidence retained: ' + name)
        return target
    part = target.with_name(target.name + '.part')
    deadline = time.monotonic() + 180
    for attempt in range(1, 5):
        offset = part.stat().st_size if part.exists() else 0
        if offset == size:
            break
        if offset > size:
            raise ValueError('Oversize partial asset: ' + name)
        headers = {'User-Agent': 'interview-portfolio-repro/1', 'Accept-Encoding': 'identity'}
        if offset:
            headers['Range'] = f'bytes={offset}-'
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, context=ssl.create_default_context(cafile=str(CA)), timeout=30) as response:
                status = response.status
                if offset and (status != 206 or not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-')):
                    raise RuntimeError('Server refused exact resume; keep partial, do not silently concatenate')
                if not offset and status != 200:
                    raise RuntimeError(f'Unexpected initial HTTP {status}')
                with part.open('ab' if part.exists() else 'xb') as stream:
                    while True:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise TimeoutError('Asset total deadline exceeded')
                        sock = getattr(getattr(getattr(response, 'fp', None), 'raw', None), '_sock', None)
                        if sock is not None:
                            sock.settimeout(min(30, remaining))
                        chunk = response.read1(64 * 1024)
                        if not chunk:
                            break
                        if stream.tell() + len(chunk) > size:
                            raise RuntimeError('Response exceeds pinned size')
                        stream.write(chunk)
            events.append({'asset': name, 'attempt': attempt, 'offset': offset, 'status': status, 'at': now()})
            break
        except Exception as exc:
            events.append({'asset': name, 'attempt': attempt, 'offset': offset, 'error': type(exc).__name__ + ': ' + str(exc), 'at': now()})
            if attempt == 4:
                raise
            time.sleep(2)
    if part.stat().st_size != size or digest(part) != sha:
        raise ValueError('Downloaded asset failed integrity: ' + name)
    part.rename(target)
    return target


def run(argv, label, record, logs):
    stdout, stderr = logs / (label + '.stdout.txt'), logs / (label + '.stderr.txt')
    env = os.environ.copy()
    env.update(PYTHONUTF8='1', PIP_CERT=str(CA), REQUESTS_CA_BUNDLE=str(CA),
               SSL_CERT_FILE=str(CA), PIP_DISABLE_PIP_VERSION_CHECK='1',
               CUDA_VISIBLE_DEVICES='-1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    start = time.perf_counter()
    step = {'argv': [str(x) for x in argv], 'started_at': now(), 'stdout': stdout.name, 'stderr': stderr.name}
    with stdout.open('wb') as out, stderr.open('wb') as err:
        result = subprocess.run([str(x) for x in argv], cwd=ROOT, env=env, stdout=out, stderr=err, check=False)
    step.update(exit_code=result.returncode, completed_at=now(), elapsed_seconds=time.perf_counter() - start,
                stdout_sha256=digest(stdout), stderr_sha256=digest(stderr))
    record['steps'].append(step)
    save(logs / 'run.json', record)
    print(label, result.returncode, flush=True)
    if result.returncode:
        raise RuntimeError(label + ' failed; see original stderr/stdout')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['assets', 'install'], required=True)
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    logs = ROOT / 'runs' / (stamp + '-' + args.stage)
    logs.mkdir(parents=True, exist_ok=False)
    assets = ROOT / 'downloads'
    assets.mkdir(exist_ok=True)
    record = {'started_at': now(), 'stage': args.stage, 'source_sha256': digest(__file__), 'steps': [], 'download_events': [],
              'status': 'running', 'community_build': True, 'official_linux_vllm': False, 'gpu_used': False,
              'asset_manifest': [{'name': n, 'url': u, 'size': s, 'sha256': h} for n, u, s, h in ASSETS]}
    shutil.copyfile(__file__, logs / 'prepare.py')
    shutil.copyfile(ROOT / 'range_fetch.py', logs / 'range_fetch.py')
    save(logs / 'run.json', record)
    try:
        paths = [download(asset, assets, record['download_events']) for asset in ASSETS]
        save(logs / 'run.json', record)
        python_root = ROOT / 'runtime'
        if not python_root.exists():
            # Archive members are checked before any extraction, never extracted over existing files.
            with zipfile.ZipFile(paths[0]) as archive:
                selected = [n for n in archive.namelist() if n.startswith('tools/') and not n.endswith('/')]
                for name in selected:
                    dest = (python_root / name.removeprefix('tools/')).resolve()
                    if not dest.is_relative_to(python_root.resolve()):
                        raise ValueError('Archive path traversal')
                for name in selected:
                    dest = python_root / name.removeprefix('tools/')
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(name) as src, dest.open('xb') as dst:
                        shutil.copyfileobj(src, dst)
        py = python_root / 'python.exe'
        run([py, '-c', 'import sys; assert sys.version_info[:3] == (3,13,14); print(sys.version)'], 'python-identity', record, logs)
        if args.stage == 'install':
            if not (python_root / 'Lib/site-packages/pip').exists():
                run([py, paths[1], '--no-warn-script-location'], 'bootstrap-pip', record, logs)
            torch_manifest_path = ROOT / 'torch_official_manifest.json'
            torch_spec = json.loads(torch_manifest_path.read_text(encoding='utf-8'))
            record['torch_asset'] = torch_spec
            shutil.copyfile(torch_manifest_path, logs / torch_manifest_path.name)
            torch_wheel = download(tuple(torch_spec[k] for k in ('name','url','size','sha256')), assets, record['download_events'])
            run([py, '-m', 'pip', 'install', torch_wheel, 'torchvision==0.29.0', 'torchaudio==2.11.0',
                 '--index-url', 'https://download.pytorch.org/whl/cu130', '--report', logs / 'torch-install.json',
                 '--no-warn-script-location'], 'torch-install', record, logs)
            run([py, '-m', 'pip', 'install', 'triton-windows==3.8.0.post29', paths[2], paths[3],
                 '--report', logs / 'vllm-install.json', '--no-warn-script-location'], 'vllm-install', record, logs)
            run([py, '-m', 'pip', 'check'], 'pip-check', record, logs)
            run([py, '-m', 'pip', 'freeze', '--all'], 'freeze', record, logs)
        record['status'] = 'completed'
    except Exception as exc:
        record['status'] = 'failed'
        record['error'] = type(exc).__name__ + ': ' + str(exc)
        raise
    finally:
        record['completed_at'] = now()
        record['source_unchanged'] = digest(__file__) == record['source_sha256']
        save(logs / 'run.json', record)


if __name__ == '__main__':
    main()
