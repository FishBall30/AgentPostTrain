"""Copy only reviewed text evidence; never weights, chunks or the runtime."""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import re
import shutil

ROOT=Path(__file__).resolve().parent

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    destination=args.output.resolve()
    if destination==ROOT or ROOT.is_relative_to(destination) or destination.is_relative_to(ROOT):
        raise ValueError('use a new sibling or external evidence directory')
    if destination.exists():raise FileExistsError('preserve existing exports')
    selected=[p for p in ROOT.iterdir() if p.is_file() and p.suffix in ('.py','.json','.md')]
    selected += [p for p in (ROOT/'vendor').rglob('*') if p.is_file() and (p.suffix in ('.py','.json') or p.name=='LICENSE')]
    selected += [p for p in (ROOT/'runs').rglob('*') if p.is_file() and p.suffix in ('.json','.txt','.py') and 'chunks' not in p.relative_to(ROOT).parts]
    selected=sorted(set(selected))
    # Fail closed on common credential formats. No env values are inspected.
    patterns=[r'gh[pousr]_[A-Za-z0-9]{30,}',r'github_pat_[A-Za-z0-9_]{30,}',r'sk-ant-[A-Za-z0-9_-]{20,}',r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----']
    for path in selected:
        if path.stat().st_size>20_000_000:raise ValueError('unexpected oversized public text: '+str(path))
        text=path.read_text(encoding='utf-8')
        if any(re.search(pattern,text) for pattern in patterns):raise ValueError('credential-shaped text requires review: '+str(path))
    destination.mkdir(parents=True)
    files={}
    for path in selected:
        relative=path.relative_to(ROOT);before=sha(path);target=destination/relative
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
        after=sha(target)
        if before!=after or sha(path)!=before:raise RuntimeError('source changed during export')
        files[relative.as_posix()]={'bytes':path.stat().st_size,'sha256':before,'copy_identical':True}
    record={'created_at':datetime.now(timezone.utc).isoformat(),'scope':'text-only evidence export; original logs unchanged',
            'source_directory':str(ROOT),'files':files,'excluded':'downloads/, runtime/, download chunks/partials, __pycache__; original local artifacts retained'}
    (destination/'public_export.json').write_text(json.dumps(record,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps({'files':len(files),'bytes':sum(v['bytes']for v in files.values()),'destination':str(destination)}))

if __name__=='__main__':main()
