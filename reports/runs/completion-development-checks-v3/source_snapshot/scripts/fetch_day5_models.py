"""Download fixed official Qwen/BGE revisions with LFS/Git blob verification."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import ssl
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from agentposttrain.model_assets import sha256, verify_model
from fetch_tokenizer import Redirects, official
from setup_day5 import write, now

MODELS = {
 'qwen': {'model_id':'Qwen/Qwen2.5-1.5B-Instruct','revision':'989aa7980e4cf806f80c7fef2b1adb7bc71aa306',
          'license':'apache-2.0', 'files':['config.json','generation_config.json','tokenizer.json','tokenizer_config.json',
                      'merges.txt','vocab.json','LICENSE','README.md','model.safetensors']},
 'bge': {'model_id':'BAAI/bge-small-zh-v1.5','revision':'7999e1d3359715c523056ef9478215996d62a620',
         'license':'mit', 'files':['config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json',
                                   'vocab.txt','README.md','model.safetensors']}}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resolve-manifests',action='store_true')
    parser.add_argument('--ca-bundle',type=Path,default=Path('C:/Program Files/Git/ucrt64/etc/ssl/certs/ca-bundle.crt'))
    parser.add_argument('--output',type=Path)
    parser.add_argument('--model',choices=['all','qwen','bge'],default='all')
    args=parser.parse_args()
    if not args.ca_bundle.is_file(): parser.error('trusted CA bundle required')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    folder=args.output or ROOT/'reports/runs/day5-model-download'/stamp
    folder.mkdir(parents=True,exist_ok=False)
    for name in ['fetch_day5_models.py','fetch_tokenizer.py']:
        (folder/(name+'.executed')).write_bytes((ROOT/'scripts'/name).read_bytes())
    record={'started_at':now(),'status':'running','tls_verification':True,'models':{},'steps':[]}
    write(folder/'run.json',record)
    opener=urllib.request.build_opener(urllib.request.HTTPSHandler(context=ssl.create_default_context(cafile=str(args.ca_bundle))),Redirects())
    try:
        for key, spec in MODELS.items():
            if args.model!='all' and key!=args.model: continue
            target=ROOT/'artifacts/models'/key
            target.mkdir(parents=True,exist_ok=True)
            manifest_path=ROOT/'data/manifests'/('day5_'+key+'.json')
            if args.resolve_manifests:
                if manifest_path.exists(): raise ValueError('manifest already exists: '+key)
                url=f"https://huggingface.co/api/models/{spec['model_id']}/revision/{spec['revision']}?blobs=true"
                with opener.open(url,timeout=60) as response: metadata=json.load(response)
                if metadata['sha']!=spec['revision']: raise ValueError('wrong revision')
                write(folder/(key+'.metadata.json'),metadata)
                siblings={f['rfilename']:f for f in metadata['siblings']}
                entries=[{'path':name,'size_bytes':siblings[name]['size'],
                          'upstream_blob_id':siblings[name]['blobId'],
                          'upstream_lfs_sha256':siblings[name].get('lfs',{}).get('sha256')} for name in spec['files']]
            else:
                pinned=json.loads(manifest_path.read_text(encoding='utf-8'))
                if pinned['revision']!=spec['revision'] or pinned['model_id']!=spec['model_id']: raise ValueError('wrong manifest identity')
                entries=pinned['files']
            for entry in entries:
                dest=target/entry['path']
                url=f"https://huggingface.co/{spec['model_id']}/resolve/{spec['revision']}/{entry['path']}"
                step={'model':key,'file':entry['path'],'started_at':now(),'source_url':url}
                record['steps'].append(step);write(folder/'run.json',record)
                if dest.exists(): step['action']='reused_verified'
                else:
                    partial_dir=ROOT/'artifacts/downloads'/('model-files-'+stamp)
                    partial_dir.mkdir(parents=True,exist_ok=True)
                    partial=partial_dir/(key+'-'+dest.name+'.partial')
                    deadline=time.monotonic()+3600
                    with opener.open(urllib.request.Request(url,headers={'Accept-Encoding':'identity'}),timeout=120) as response, partial.open('xb') as out:
                        if response.status!=200 or not official(response.url): raise ValueError('unexpected response')
                        count=0
                        while chunk:=response.read(4*1024*1024):
                            count+=len(chunk)
                            if count>entry['size_bytes'] or time.monotonic()>deadline: raise ValueError('download size/deadline exceeded')
                            out.write(chunk)
                    dest=partial
                    step['action']='downloaded_verified'
                if dest.stat().st_size!=entry['size_bytes']: raise ValueError('asset size mismatch')
                actual=sha256(dest)
                if entry.get('sha256') and entry['sha256']!=actual: raise ValueError('pinned SHA256 mismatch')
                if entry.get('upstream_lfs_sha256'):
                    if actual!=entry['upstream_lfs_sha256']: raise ValueError('LFS hash mismatch')
                else:
                    data=dest.read_bytes()
                    blob=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
                    if blob!=entry['upstream_blob_id']: raise ValueError('Git blob mismatch')
                entry['sha256']=actual
                if dest!=target/entry['path']: dest.rename(target/entry['path'])
                step.update(sha256=actual,size_bytes=entry['size_bytes'],finished_at=now())
                write(folder/'run.json',record)
                print(key,entry['path'],'verified',flush=True)
            if args.resolve_manifests:
                write(manifest_path,{'schema_version':1,'model_id':spec['model_id'],'revision':spec['revision'],
                                    'license':spec['license'],'files':entries})
            record['models'][key]=verify_model(target,manifest_path)
            (folder/manifest_path.name).write_bytes(manifest_path.read_bytes())
        record.update(status='completed',exit_code=0)
    except Exception as exc:
        record.update(status='failed',exit_code=1,error_type=type(exc).__name__)
        # Avoid persisting redirected signed URLs or credentials in exceptions.
        print('Asset download failed; type='+type(exc).__name__,file=sys.stderr)
    record['finished_at']=now();write(folder/'run.json',record)
    print(json.dumps({'status':record['status'],'record':str(folder/'run.json')}))
    return record['exit_code']

if __name__=='__main__': raise SystemExit(main())
