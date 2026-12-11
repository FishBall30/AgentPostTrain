"""Serve verified Qwen 7B through raw-token vLLM on loopback only."""
from __future__ import annotations
import argparse,hashlib,importlib.metadata,json,os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--identity-output',type=Path,required=True)
    parser.add_argument('--port',type=int,default=18732)
    parser.add_argument('--adapter',type=Path)
    parser.add_argument('--enable-prefix-caching',action='store_true',
        help='Explicitly cache shared prompt prefixes; recorded in service identity.')
    args=parser.parse_args()
    if not 1024<=args.port<=65535:parser.error('invalid port')
    if args.identity_output.exists():raise FileExistsError('identity output already exists')
    spec=json.loads(args.manifest.read_text(encoding='utf-8'))
    if spec['model_id']!='Qwen/Qwen2.5-7B-Instruct' or spec['revision']!='a09a35458c702b33eeacc393d103063234e8bc28':raise ValueError('fixed official model required')
    hashes={}
    for item in spec['files']:
        path=(args.model/item['path']).resolve()
        if not path.is_relative_to(args.model.resolve()) or path.stat().st_size!=item['size_bytes'] or sha(path)!=item['sha256']:raise ValueError('model asset mismatch: '+item['path'])
        hashes[item['path']]=item['sha256']
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',
        VLLM_NO_USAGE_STATS='1',DO_NOT_TRACK='1',VLLM_USE_FLASHINFER_TOPK='0',VLLM_USE_FLASHINFER_SAMPLER='0')
    for key in list(os.environ):
        if key.startswith(('OPENAI_','ANTHROPIC_')) or key in ('HF_TOKEN','HUGGING_FACE_HUB_TOKEN'):os.environ.pop(key,None)
    triton=ROOT/'runtime/Lib/site-packages/triton/backends/nvidia'
    if (triton/'bin/ptxas.exe').is_file():
        os.environ.update(CUDA_PATH=str(triton),CUDA_HOME=str(triton),PATH=str(triton/'bin')+os.pathsep+os.environ.get('PATH',''))
    sys.path.insert(0,str(ROOT/'vendor'))
    import vllm_launcher  # Pinned vendor uvloop shim before vLLM initialization.
    from vllm import LLM,SamplingParams
    from vllm.config import AttentionConfig
    from raw_api import create_app
    from serve_probe import AdapterEngine
    import uvicorn
    options={};adapter_hashes={}
    if args.adapter:
        config=json.loads((args.adapter/'adapter_config.json').read_text(encoding='utf-8'))
        if config.get('peft_type')!='LORA' or type(config.get('r'))is not int or not 1<=config['r']<=64:raise ValueError('LoRA rank1..64 required')
        adapter_hashes={n:sha(args.adapter/n) for n in ('adapter_config.json','adapter_model.safetensors')}
        options.update(enable_lora=True,max_lora_rank=max(8,2**(config['r']-1).bit_length()),max_loras=1)
    llm=LLM(model=str(args.model.resolve()),dtype='bfloat16',trust_remote_code=False,
        quantization='bitsandbytes',gpu_memory_utilization=.75,max_model_len=4096,max_num_seqs=4,
        max_num_batched_tokens=4096,enforce_eager=True,enable_prefix_caching=args.enable_prefix_caching,generation_config='vllm',
        attention_config=AttentionConfig(backend='TRITON_ATTN'),seed=20261211,**options)
    if args.adapter:
        from vllm.lora.request import LoRARequest
        adapter=LoRARequest('portfolio-selected-adapter',1,str(args.adapter.resolve()))
        if llm.llm_engine.add_lora(adapter)is not True:raise RuntimeError('adapter preload failed')
        llm.llm_engine=AdapterEngine(llm.llm_engine,adapter)
    identity={'backend':'vLLM 0.34.0 community Windows + official BNB plugin',
        'assets':{'model_id':spec['model_id'],'revision':spec['revision'],'files_sha256':hashes},
        'manifest_sha256':sha(args.manifest),'max_context':4096,'adapter_files_sha256':adapter_hashes,
        'quantization':'NF4 double quantization via official vllm-bnb-plugin','compute_dtype':'bfloat16',
        'sampling':{'top_p':.95,'top_k':20,'repetition_penalty':1.05,'temperature_and_seed':'explicit per request',
            'skip_special_tokens':False,'json_repair':False,'structured_decoding':False},
        'template':'official apply_chat_template(tokenize=True, add_generation_prompt=True)',
        'source_sha256':{n:sha(ROOT/n) for n in ('serve_raw.py','raw_api.py','serve_probe.py','vendor/vllm_launcher.py','vendor/engine_dispatcher.py')},
        'packages':{n:importlib.metadata.version(n) for n in ('vllm','torch','transformers','vllm-bnb-plugin','bitsandbytes')},
        'prefix_caching':args.enable_prefix_caching,'memory_fraction':.75,'max_num_seqs':4,'official_linux':False}
    identity['identity_sha256']=hashlib.sha256(json.dumps(identity,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
    args.identity_output.parent.mkdir(parents=True,exist_ok=True)
    args.identity_output.write_text(json.dumps(identity,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    app=create_app(llm.llm_engine,llm.get_tokenizer(),identity,SamplingParams)
    uvicorn.run(app,host='127.0.0.1',port=args.port,loop='asyncio',log_level='info')

if __name__=='__main__':main()
