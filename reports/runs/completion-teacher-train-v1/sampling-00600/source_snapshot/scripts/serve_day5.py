"""Linux vLLM launch entry; refuses unsupported native Windows hosts."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from agentposttrain.model_assets import verify_model


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir',type=Path,default=ROOT/'artifacts/models/qwen')
    parser.add_argument('--port',type=int,default=8000)
    parser.add_argument('--launch',action='store_true',help='Actually launch; otherwise print validated command.')
    args=parser.parse_args()
    if not 1024<=args.port<=65535: parser.error('port must be in [1024,65535]')
    if platform.system()!='Linux':
        print(json.dumps({'status':'blocked','reason':'vLLM requires Linux; native Windows is unsupported',
                          'platform':platform.system(),'server_started':False}));return 3
    identity=verify_model(args.model_dir,ROOT/'data/manifests/day5_qwen.json')
    try:version=importlib.metadata.version('vllm')
    except importlib.metadata.PackageNotFoundError:
        print(json.dumps({'status':'blocked','reason':'vllm is not installed','server_started':False}));return 3
    command=[sys.executable,'-m','vllm.entrypoints.openai.api_server','--model',str(args.model_dir),
             '--served-model-name',identity['model_id'],'--host','127.0.0.1','--port',str(args.port),
             '--dtype','bfloat16','--max-model-len','8192','--gpu-memory-utilization','0.8']
    print(json.dumps({'vllm_version':version,'model':identity,'command':command,'launch_requested':args.launch}))
    return subprocess.call(command) if args.launch else 0

if __name__=='__main__':raise SystemExit(main())
