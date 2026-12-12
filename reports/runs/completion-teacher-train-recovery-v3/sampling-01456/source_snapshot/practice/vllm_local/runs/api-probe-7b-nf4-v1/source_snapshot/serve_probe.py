"""Local-only community Windows vLLM API for a bounded real inference probe.

Uses the pinned MIT-licensed community HTTP dispatcher; official Linux vLLM
deployment is not claimed. The model path must already exist locally.
"""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent


class AdapterEngine:
    """Give this single-adapter service an explicit adapter on every request."""
    def __init__(self,engine,request):
        self._engine,self._request=engine,request
    def __getattr__(self,name):return getattr(self._engine,name)
    def add_request(self,request_id,prompt,params):
        return self._engine.add_request(request_id,prompt,params,lora_request=self._request)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--port',type=int,default=18731)
    parser.add_argument('--memory',type=float,default=.5)
    parser.add_argument('--context',type=int,default=2048)
    parser.add_argument('--max-seqs',type=int,default=4)
    parser.add_argument('--adapter',type=Path)
    parser.add_argument('--quantization',choices=('none','bitsandbytes'),default='none')
    parser.add_argument('--dtype',choices=('float16','bfloat16'),default='float16')
    args=parser.parse_args()
    if not args.model.is_dir() or not (args.model/'config.json').is_file():
        parser.error('model must be an existing local HF directory')
    if not 1024<=args.port<=65535 or not .2<=args.memory<=.9 or not 512<=args.context<=8192 or not 1<=args.max_seqs<=16:
        parser.error('bounded port, memory, context and sequence budget required')
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',
        VLLM_NO_USAGE_STATS='1',DO_NOT_TRACK='1',CUDA_DEVICE_ORDER='PCI_BUS_ID',
        VLLM_USE_FLASHINFER_TOPK='0',VLLM_USE_FLASHINFER_SAMPLER='0')
    # No external service credentials belong in this local subprocess.
    for key in list(os.environ):
        if key.startswith(('OPENAI_','ANTHROPIC_')) or key in ('HF_TOKEN','HUGGING_FACE_HUB_TOKEN'):
            os.environ.pop(key,None)
    runtime=ROOT/'runtime'
    triton=runtime/'Lib/site-packages/triton/backends/nvidia'
    if (triton/'bin/ptxas.exe').is_file():
        os.environ['CUDA_PATH']=str(triton)
        os.environ['CUDA_HOME']=str(triton)
        os.environ['PATH']=str(triton/'bin')+os.pathsep+os.environ.get('PATH','')
    sys.path.insert(0,str(ROOT/'vendor'))
    from vllm_launcher import create_app  # Also installs the documented Windows uvloop shim.
    from vllm import LLM
    from vllm.config import AttentionConfig
    import uvicorn
    options={}
    if args.quantization!='none':options['quantization']=args.quantization
    if args.adapter:
        import json
        config=json.loads((args.adapter/'adapter_config.json').read_text(encoding='utf-8'))
        if config.get('peft_type')!='LORA' or type(config.get('r'))is not int or not 1<=config['r']<=64 or not (args.adapter/'adapter_model.safetensors').is_file():
            raise ValueError('local standard LoRA rank1..64 with safetensors required')
        options.update(enable_lora=True,max_lora_rank=max(8,2**(config['r']-1).bit_length()),max_loras=1)
    llm=LLM(model=str(args.model.resolve()),dtype=args.dtype,trust_remote_code=False,
        gpu_memory_utilization=args.memory,max_model_len=args.context,max_num_seqs=args.max_seqs,
        max_num_batched_tokens=args.context,enforce_eager=True,enable_prefix_caching=False,
        attention_config=AttentionConfig(backend='TRITON_ATTN'),seed=20261211,**options)
    if args.adapter:
        from vllm.lora.request import LoRARequest
        adapter=LoRARequest('portfolio-selected-adapter',1,str(args.adapter.resolve()))
        if llm.llm_engine.add_lora(adapter) is not True:raise RuntimeError('adapter preload did not succeed')
        llm.llm_engine=AdapterEngine(llm.llm_engine,adapter)
        print('EXPLICIT_ADAPTER_PRELOADED_AND_BOUND_TO_ALL_REQUESTS',str(args.adapter.resolve()),flush=True)
    app=create_app(llm,'portfolio-local-qwen',task='generate')
    uvicorn.run(app,host='127.0.0.1',port=args.port,loop='asyncio',log_level='info')


if __name__=='__main__':
    main()
