"""Bounded loopback client for the explicitly identified community Windows vLLM.

Raw output token IDs are decoded locally with special tokens preserved. Only a
terminal EOS is removed from the action text. No JSON parsing/repair or native
tool protocol occurs in this transport; DialogueSession supplies that guard.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import math
from pathlib import Path
import threading
import time
from urllib import request,error,parse

from .completion_tasks import canonical,digest
from .inference import BackendError,_strict_object
from .model_assets import verify_model,sha256


class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        raise BackendError('LOCAL_REDIRECT_FORBIDDEN')


class LocalVLLMModel:
    def __init__(self,model_dir,manifest_path,*,endpoint='http://127.0.0.1:18731',adapter_path=None,
                 seed=20261211,max_context=4096,timeout_s=180):
        url=parse.urlsplit(endpoint)
        if (url.scheme!='http' or url.hostname!='127.0.0.1' or url.username or url.password or url.query
                or url.fragment or url.path not in ('','/') or not url.port or not 1024<=url.port<=65535):
            raise ValueError('explicit loopback-only HTTP service required')
        if type(seed) is not int or not 0<=seed<2**63 or type(max_context) is not int or not 256<=max_context<=8192:
            raise ValueError('invalid bounded seed/context')
        if type(timeout_s) not in (int,float) or not 1<=timeout_s<=300:raise ValueError('invalid timeout')
        self.endpoint=endpoint.rstrip('/');self.timeout_s=timeout_s;self.calls=[];self.lock=threading.Lock();self.counter=0
        self.assets=verify_model(model_dir,manifest_path)
        if self.assets['model_id']!='Qwen/Qwen2.5-7B-Instruct':raise ValueError('expected fixed Qwen7B')
        self.seed,self.max_context=seed,max_context
        self.adapter_files={}
        if adapter_path:
            self.adapter_files={name:sha256(Path(adapter_path)/name) for name in ('adapter_config.json','adapter_model.safetensors')}
        self.health=self._http('/health')
        expected={k:self.assets[k] for k in ('model_id','revision','files_sha256')}
        if (self.health.get('status')!='ready' or self.health.get('assets')!=expected
                or self.health.get('manifest_sha256')!=sha256(manifest_path)
                or self.health.get('adapter_files_sha256')!=self.adapter_files
                or self.health.get('max_context')!=max_context or self.health.get('official_linux') is not False):
            raise ValueError('local service identity does not match exact requested model/adapter/context')
        identity=self.health.get('identity_sha256')
        if type(identity) is not str or len(identity)!=64:raise ValueError('missing server identity hash')
        if digest({k:v for k,v in self.health.items() if k not in {'status','identity_sha256'}})!=identity:
            raise ValueError('server identity hash does not bind its advertised fields')
        from transformers import AutoTokenizer
        self.tokenizer=AutoTokenizer.from_pretrained(str(model_dir),local_files_only=True,trust_remote_code=False,use_fast=True)
        if not self.tokenizer.is_fast:raise ValueError('actual fast tokenizer required')

    def _http(self,path,body=None):
        data=None if body is None else canonical(body).encode('utf-8')
        req=request.Request(self.endpoint+path,data=data,headers={'Content-Type':'application/json'})
        try:
            with request.build_opener(request.ProxyHandler({}),NoRedirect()).open(req,timeout=self.timeout_s) as response:
                raw=response.read(4*1024*1024+1)
                if response.status!=200:raise BackendError('LOCAL_HTTP_STATUS')
        except error.HTTPError as exc:
            try:raw=exc.read(4*1024*1024+1)
            finally:exc.close()
            with self.lock:self.calls.append({'status':'failed','http_status':exc.code,'raw_response':raw.decode('utf-8',errors='replace')})
            raise BackendError('LOCAL_HTTP_ERROR') from None
        except (error.URLError,TimeoutError,OSError):
            raise BackendError('LOCAL_TRANSPORT_FAILURE') from None
        if len(raw)>4*1024*1024:raise BackendError('LOCAL_RESPONSE_SIZE_LIMIT')
        try:return _strict_object(raw.decode('utf-8'))
        except UnicodeError:raise BackendError('LOCAL_RESPONSE_ENCODING') from None

    def generate(self,conversations,*,temperature=0.,max_new_tokens=256):
        if type(conversations) is not list or not 1<=len(conversations)<=4:raise ValueError('local concurrent batch must be 1..4')
        if type(temperature) not in (int,float) or not math.isfinite(temperature) or not 0<=temperature<=2:raise ValueError('invalid temperature')
        if type(max_new_tokens) is not int or not 1<=max_new_tokens<=1024:raise ValueError('invalid generation limit')
        prepared=[]
        for messages in conversations:
            ids=self.tokenizer.apply_chat_template(messages,tokenize=True,return_dict=False,add_generation_prompt=True)
            if len(ids)+max_new_tokens>self.max_context:raise ValueError('CONTEXT_LIMIT; no truncation')
            with self.lock:seed=(self.seed+self.counter)%(2**63);self.counter+=1
            prepared.append((messages,ids,seed))
        def one(item):
            messages,ids,seed=item
            body={'messages':messages,'temperature':float(temperature),'max_new_tokens':max_new_tokens,'seed':seed}
            response=self._http('/generate',body)
            with self.lock:self.calls.append({'status':'returned','request':body,'response':response})
            tokens=response.get('output_ids')
            if (type(tokens) is not list or any(type(i) is not int or not 0<=i<len(self.tokenizer) for i in tokens)
                    or any(type(response.get(k)) is not int for k in ('input_tokens','output_tokens','seed','max_new_tokens'))
                    or len(tokens)>max_new_tokens or response.get('output_tokens')!=len(tokens)
                    or response.get('input_tokens')!=len(ids) or response.get('prompt_ids_sha256')!=digest(ids)
                    or response.get('identity_sha256')!=self.health['identity_sha256']
                    or response.get('seed')!=seed or response.get('temperature')!=float(temperature)
                    or response.get('max_new_tokens')!=max_new_tokens or response.get('finish_reason') not in ('stop','length')):
                raise BackendError('LOCAL_RESPONSE_CONTRACT_MISMATCH')
            raw=self.tokenizer.decode(tokens,skip_special_tokens=False)
            if response.get('raw_text')!=raw:raise BackendError('LOCAL_RAW_TOKEN_DECODE_MISMATCH')
            action_ids=tokens[:-1] if tokens and tokens[-1]==self.tokenizer.eos_token_id and response['finish_reason']=='stop' else tokens
            return {'text':self.tokenizer.decode(action_ids,skip_special_tokens=False),'raw_generated_text':raw,
                    'output_ids':tokens,'input_tokens':len(ids),'output_tokens':len(tokens),
                    'finish_reason':response['finish_reason'],'temperature':float(temperature),
                    'server_response':response,'backend':'community Windows vLLM raw-token HTTP'}
        start=time.perf_counter()
        with ThreadPoolExecutor(max_workers=len(prepared)) as pool:outputs=list(pool.map(one,prepared))
        elapsed=time.perf_counter()-start
        for output in outputs:output.update(batch_seconds=elapsed,batch_size=len(prepared))
        return outputs

    def metadata(self):
        return {'assets':self.assets,'backend':'community Windows vLLM raw-token HTTP (not official Linux)',
                'server_identity':self.health,'adapter_files_sha256':self.adapter_files,
                'seed':self.seed,'max_context':self.max_context,'endpoint':self.endpoint,
                'timing_scope':'synchronous client batch wall time including loopback HTTP, not pure model kernel latency'}
