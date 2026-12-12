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


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--port',type=int,default=18731)
    parser.add_argument('--memory',type=float,default=.5)
    parser.add_argument('--context',type=int,default=2048)
    parser.add_argument('--max-seqs',type=int,default=4)
    args=parser.parse_args()
    if not args.model.is_dir() or not (args.model/'config.json').is_file():
        parser.error('model must be an existing local HF directory')
    if not 1024<=args.port<=65535 or not .2<=args.memory<=.9 or not 512<=args.context<=8192 or not 1<=args.max_seqs<=16:
        parser.error('bounded port, memory, context and sequence budget required')
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',
        VLLM_NO_USAGE_STATS='1',DO_NOT_TRACK='1',CUDA_DEVICE_ORDER='PCI_BUS_ID',
        VLLM_USE_FLASHINFER_TOPK='0',VLLM_USE_FLASHINFER_SAMPLER='False')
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
    llm=LLM(model=str(args.model.resolve()),dtype='float16',trust_remote_code=False,
        gpu_memory_utilization=args.memory,max_model_len=args.context,max_num_seqs=args.max_seqs,
        max_num_batched_tokens=args.context,enforce_eager=True,enable_prefix_caching=False,
        attention_config=AttentionConfig(backend='TRITON_ATTN'),seed=20261211)
    app=create_app(llm,'portfolio-local-qwen',task='generate')
    uvicorn.run(app,host='127.0.0.1',port=args.port,loop='asyncio',log_level='info')


if __name__=='__main__':
    main()
