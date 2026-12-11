"""Offline verification of pinned safetensors and tokenizer/model profiles."""
import hashlib
import json
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk := stream.read(4 * 1024 * 1024): h.update(chunk)
    return h.hexdigest()


def verify_model(directory, manifest_path):
    directory = Path(directory)
    manifest = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    if manifest.get('schema_version') != 1 or not manifest.get('files'):
        raise ValueError('invalid model manifest')
    checked = {}
    for entry in manifest['files']:
        name = entry['path']
        if Path(name).name != name or name in checked: raise ValueError('unsafe or duplicate model filename')
        path = directory/name
        if path.is_symlink() or not path.is_file() or path.stat().st_size != entry['size_bytes']:
            raise ValueError('model asset missing or size changed: '+name)
        actual = sha256(path)
        if actual != entry['sha256']: raise ValueError('model hash mismatch: '+name)
        checked[name] = actual
    actual_names = {p.name for p in directory.iterdir()}
    if actual_names != set(checked): raise ValueError('unmanifested model directory content')
    return {'model_id':manifest['model_id'],'revision':manifest['revision'],
            'license':manifest['license'],'files_sha256':checked,
            'manifest_sha256':sha256(manifest_path)}
