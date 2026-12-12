"""Strict loopback request contract, with raw model tokens and no JSON repair."""
from __future__ import annotations
import asyncio
from contextlib import asynccontextmanager
import hashlib,json,time,uuid
from typing import Literal
from fastapi import FastAPI,HTTPException,Request
from pydantic import BaseModel,ConfigDict,Field,StrictInt,StrictFloat,StrictStr
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'vendor'))
from engine_dispatcher import EngineDispatcher,EngineDispatchFailure

def ids_hash(ids):return hashlib.sha256(json.dumps(ids,separators=(',',':'),allow_nan=False).encode('ascii')).hexdigest()

class Message(BaseModel):
    model_config=ConfigDict(extra='forbid')
    role:Literal['system','user','assistant']
    content:StrictStr=Field(min_length=1,max_length=65536)

class Generation(BaseModel):
    model_config=ConfigDict(extra='forbid')
    messages:list[Message]=Field(min_length=1,max_length=128)
    temperature:StrictFloat=Field(ge=0,le=2,allow_inf_nan=False)
    max_new_tokens:StrictInt=Field(ge=1,le=512)
    seed:StrictInt=Field(ge=0,le=2**31-1)

def create_app(engine,tokenizer,identity,sampling_factory,*,request_timeout=120):
    dispatcher=EngineDispatcher(engine)
    semaphore=asyncio.Semaphore(8)
    @asynccontextmanager
    async def lifespan(app):
        task=asyncio.create_task(dispatcher.run())
        try:yield
        finally:
            dispatcher.stop();await task
            for rid in tuple(dispatcher.queues):dispatcher.abort(rid)
    app=FastAPI(lifespan=lifespan,docs_url=None,redoc_url=None,openapi_url=None)
    @app.get('/health')
    async def health():return {'status':'ready',**identity}
    @app.post('/generate')
    async def generate(body:Generation,request:Request):
        visible=[m.model_dump() for m in body.messages]
        if len(json.dumps(visible,ensure_ascii=False).encode('utf-8'))>131072:raise HTTPException(413,'input bytes exceeded')
        ids=tokenizer.apply_chat_template(visible,tokenize=True,add_generation_prompt=True,return_dict=False)
        if type(ids)is not list or not ids or any(type(v)is not int or v<0 for v in ids):raise HTTPException(500,'invalid tokenizer result')
        if len(ids)+body.max_new_tokens>identity['max_context']:raise HTTPException(422,'CONTEXT_LIMIT; no truncation')
        try:await asyncio.wait_for(semaphore.acquire(),timeout=.1)
        except TimeoutError:raise HTTPException(503,'request admission limit')
        rid='raw-'+uuid.uuid4().hex;completed=False;start=time.perf_counter()
        try:
            params=sampling_factory(temperature=float(body.temperature),max_tokens=body.max_new_tokens,seed=body.seed,
                top_p=.95,top_k=20,repetition_penalty=1.05,skip_special_tokens=False,
                stop_token_ids=[tokenizer.eos_token_id],ignore_eos=False)
            queue=dispatcher.add_request(rid,{'prompt_token_ids':ids},params)
            while time.perf_counter()-start<request_timeout:
                if await request.is_disconnected():raise HTTPException(499,'request disconnected')
                try:result=await asyncio.wait_for(queue.get(),timeout=1)
                except TimeoutError:continue
                if isinstance(result,EngineDispatchFailure):raise HTTPException(500,'engine execution failed')
                if not result.finished:continue
                if len(result.outputs)!=1:raise HTTPException(500,'expected exactly one completion')
                sequence=result.outputs[0];output_ids=list(sequence.token_ids)
                if result.prompt_token_ids is None or list(result.prompt_token_ids)!=ids:
                    raise HTTPException(500,'engine prompt identity mismatch')
                if sequence.finish_reason not in ('stop','length'):raise HTTPException(500,'unexpected engine stop condition')
                response={'request_id':rid,'output_ids':output_ids,'prompt_ids_sha256':ids_hash(ids),
                    'raw_text':tokenizer.decode(output_ids,skip_special_tokens=False),
                    'finish_reason':sequence.finish_reason,'stop_reason':sequence.stop_reason,
                    'input_tokens':len(ids),'output_tokens':len(output_ids),'seed':body.seed,
                    'temperature':float(body.temperature),'max_new_tokens':body.max_new_tokens,
                    'server_elapsed_seconds':time.perf_counter()-start,'backend':identity['backend'],
                    'identity_sha256':identity['identity_sha256']}
                completed=True;return response
            raise HTTPException(504,'generation deadline exceeded')
        except HTTPException as exc:
            print(json.dumps({'raw_request_id':rid,'http_status':exc.status_code,'error':exc.detail}),file=sys.stderr,flush=True)
            raise
        finally:
            if completed:dispatcher.finish(rid)
            else:dispatcher.abort(rid)
            semaphore.release()
    return app
