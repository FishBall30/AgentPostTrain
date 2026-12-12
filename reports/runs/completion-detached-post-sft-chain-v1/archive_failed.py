"""Archive a genuine failed detached job without relabeling its child records."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys

name = sys.argv[1]
assert re.fullmatch('[a-z0-9-]+', name)
root = Path(__file__).resolve().parents[2]
source = Path(__file__).parent / name
record = json.loads((source / 'supervisor.json').read_text(encoding='utf8'))
assert record['status'] == 'failed' and record['actual_process_exit_code'] != 0
folder = root / 'reports/runs' / ('completion-detached-' + name)
folder.mkdir(exist_ok=False)
for path in source.iterdir():
    if path.is_file():
        shutil.copyfile(path, folder / path.name)
for filename in ('supervise.py', 'launch.ps1', 'archive_failed.py'):
    shutil.copyfile(Path(__file__).parent / filename, folder / filename)
binding = {'observed_at': datetime.now(timezone.utc).isoformat(),
           'scope': 'Actual failed detached process receipt; preserve original child status, including interrupted running records.',
           'artifacts_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir() if p.is_file()}}
(folder / 'archive_binding.json').write_bytes((json.dumps(binding, indent=2) + '\n').encode())
print(folder)
