"""HTTP contract controls with a fake engine, explicitly not model experiments."""
from types import SimpleNamespace
import unittest
from fastapi.testclient import TestClient
from raw_api import create_app,ids_hash

class Tokenizer:
    eos_token_id=9
    def apply_chat_template(self,messages,*,tokenize,add_generation_prompt,return_dict=True):
        assert tokenize is True and add_generation_prompt is True and return_dict is False
        return [1,2,3]
    def decode(self,ids,*,skip_special_tokens):
        assert skip_special_tokens is False
        return 'raw<|assistant|><|im_end|>'

class Engine:
    def __init__(self,*,wrong_prompt=False,silent=False):
        self.pending=[];self.calls=[];self.aborted=[];self.wrong_prompt=wrong_prompt;self.silent=silent
    def add_request(self,rid,prompt,params):
        self.calls.append((rid,prompt,params));self.pending.append((rid,prompt))
    def step(self):
        if self.silent or not self.pending:return []
        rid,prompt=self.pending.pop(0)
        return [SimpleNamespace(request_id=rid,finished=True,prompt_token_ids=[99]if self.wrong_prompt else prompt['prompt_token_ids'],
            outputs=[SimpleNamespace(token_ids=[7,8,9],finish_reason='stop',stop_reason=None)])]
    def abort_request(self,ids):self.aborted.extend(ids)

def identity():return {'max_context':20,'backend':'FAKE CPU CONTRACT ONLY','identity_sha256':'test'}
def payload():return {'messages':[{'role':'user','content':'hello'}],'temperature':.8,'max_new_tokens':8,'seed':123}

class RawApiTests(unittest.TestCase):
    def test_raw_tokens_and_seed_survive_http_boundary(self):
        engine=Engine()
        with TestClient(create_app(engine,Tokenizer(),identity(),lambda **kw:kw)) as client:
            self.assertEqual(client.get('/health').json()['status'],'ready')
            response=client.post('/generate',json=payload())
        self.assertEqual(response.status_code,200)
        body=response.json();self.assertEqual(body['output_ids'],[7,8,9]);self.assertIn('<|assistant|>',body['raw_text'])
        self.assertEqual(body['prompt_ids_sha256'],ids_hash([1,2,3]));self.assertEqual(body['input_tokens'],3)
        self.assertEqual(engine.calls[0][2]['seed'],123);self.assertFalse(engine.calls[0][2]['skip_special_tokens'])
        self.assertEqual(engine.calls[0][1],{'prompt_token_ids':[1,2,3]});self.assertEqual(engine.aborted,[])
    def test_malformed_input_never_reaches_engine(self):
        engine=Engine()
        cases=[{**payload(),'seed':True},{**payload(),'seed':-1},{**payload(),'seed':2**31},
            {**payload(),'max_new_tokens':513},{**payload(),'repair_json':True},
            {**payload(),'messages':[{'role':'tool','content':'a'}]},{**payload(),'temperature':3}]
        with TestClient(create_app(engine,Tokenizer(),identity(),lambda **kw:kw)) as client:
            for body in cases:self.assertEqual(client.post('/generate',json=body).status_code,422)
        self.assertEqual(engine.calls,[])
    def test_context_overflow_is_rejected_without_truncation(self):
        engine=Engine()
        with TestClient(create_app(engine,Tokenizer(),identity(),lambda **kw:kw)) as client:
            response=client.post('/generate',json={**payload(),'max_new_tokens':18})
        self.assertEqual(response.status_code,422);self.assertEqual(engine.calls,[])
    def test_engine_prompt_mismatch_aborts_without_success(self):
        engine=Engine(wrong_prompt=True)
        with TestClient(create_app(engine,Tokenizer(),identity(),lambda **kw:kw)) as client:
            response=client.post('/generate',json=payload())
        self.assertEqual(response.status_code,500);self.assertEqual(len(engine.aborted),1)
    def test_request_deadline_aborts_owned_request(self):
        engine=Engine(silent=True)
        with TestClient(create_app(engine,Tokenizer(),identity(),lambda **kw:kw,request_timeout=.01)) as client:
            response=client.post('/generate',json=payload())
        self.assertEqual(response.status_code,504);self.assertEqual(len(engine.aborted),1)

if __name__=='__main__':unittest.main()
