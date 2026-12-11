"""Real loopback HTTP with a FAKE server/tokenizer; not a vLLM GPU benchmark."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from agentposttrain.completion_tasks import canonical,digest
from agentposttrain.local_vllm import LocalVLLMModel
from agentposttrain.inference import BackendError
from agentposttrain.model_assets import sha256


class FakeTokenizer:
    is_fast=True;eos_token_id=2
    def __len__(self):return 1000000
    def apply_chat_template(self,messages,tokenize,add_generation_prompt,**kwargs):
        text=canonical(messages)+'assistant'
        return [ord(x) for x in text] if tokenize else text
    def decode(self,ids,skip_special_tokens):
        assert skip_special_tokens is False
        return ''.join('<|im_end|>' if x==2 else '<|im_start|>' if x==3 else chr(x) for x in ids)


class LocalVLLMTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.manifest=Path(self.tmp.name)/'manifest.json';self.manifest.write_text('{}')
        self.assets={'model_id':'Qwen/Qwen2.5-7B-Instruct','revision':'fixed-test-double','files_sha256':{'fake':'b'*64}}
        self.health={'status':'ready','assets':self.assets,'manifest_sha256':sha256(self.manifest),
                     'adapter_files_sha256':{},'max_context':4096,'official_linux':False,'identity_sha256':'a'*64}
        self.health['identity_sha256']=digest({k:v for k,v in self.health.items() if k not in {'status','identity_sha256'}})
        self.mutate=None;self.requests=[];owner=self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def do_GET(self):
                data=canonical(owner.health).encode();self.send_response(200);self.end_headers();self.wfile.write(data)
            def do_POST(self):
                body=json.loads(self.rfile.read(int(self.headers['Content-Length'])));owner.requests.append(body)
                ids=[123,125,2];prompt=FakeTokenizer().apply_chat_template(body['messages'],True,True)
                response={'output_ids':ids,'output_tokens':len(ids),'input_tokens':len(prompt),
                          'prompt_ids_sha256':digest(prompt),'identity_sha256':owner.health['identity_sha256'],
                          'raw_text':FakeTokenizer().decode(ids,False),'finish_reason':'stop',
                          'seed':body['seed'],'temperature':body['temperature'],'max_new_tokens':body['max_new_tokens']}
                if owner.mutate:owner.mutate(response)
                data=canonical(response).encode();self.send_response(200);self.end_headers();self.wfile.write(data)
        self.server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
        self.url=f'http://127.0.0.1:{self.server.server_port}'
    def tearDown(self):
        self.server.shutdown();self.server.server_close();self.thread.join();self.tmp.cleanup()
    def engine(self,**kwargs):
        with patch('agentposttrain.local_vllm.verify_model',return_value=self.assets),patch('transformers.AutoTokenizer.from_pretrained',return_value=FakeTokenizer()):
            return LocalVLLMModel(self.tmp.name,self.manifest,endpoint=self.url,**kwargs)
    def test_real_http_raw_ids_special_tokens_and_input_order_are_preserved(self):
        engine=self.engine();messages=[{'role':'user','content':'真实边界测试'}]
        outputs=engine.generate([messages,messages],temperature=.8)
        self.assertEqual([o['text'] for o in outputs],['{}','{}'])
        self.assertEqual(outputs[0]['raw_generated_text'],'{}<|im_end|>')
        self.assertEqual([o['server_response']['seed'] for o in outputs],[20261211,20261212])
        self.assertEqual(len(engine.calls),2)
        self.assertTrue(all(set(x)=={'messages','temperature','max_new_tokens','seed'} for x in self.requests))
    def test_role_token_is_not_hidden_and_only_terminal_eos_is_removed(self):
        def mutate(r):r.update(output_ids=[3,123,125,2],output_tokens=4,raw_text='<|im_start|>{}<|im_end|>')
        self.mutate=mutate
        self.assertEqual(self.engine().generate([[{'role':'user','content':'x'}]])[0]['text'],'<|im_start|>{}')
    def test_template_hash_changed_identity_and_forged_decode_are_rejected(self):
        for key,value in [('prompt_ids_sha256','0'*64),('identity_sha256','0'*64),('raw_text','{}'),('input_tokens',True)]:
            with self.subTest(key=key):
                self.mutate=lambda r,k=key,v=value:r.update({k:v})
                with self.assertRaises(BackendError):self.engine().generate([[{'role':'user','content':'x'}]])
    def test_unexpected_adapter_or_model_identity_fails_before_generation(self):
        self.health['adapter_files_sha256']={'unrequested':'x'}
        with self.assertRaises(ValueError):self.engine()
        self.assertFalse(self.requests)
    def test_context_and_batch_budgets_do_not_send_requests(self):
        engine=self.engine()
        for conversations in ([[{'role':'user','content':'x'*5000}]],[[{'role':'user','content':'x'}]]*5):
            with self.assertRaises(ValueError):engine.generate(conversations)
        self.assertFalse(self.requests)
    def test_seed_and_generation_bounds_match_actual_raw_service(self):
        for value in (-1,2**31,True):
            with self.subTest(seed=value),self.assertRaises(ValueError):self.engine(seed=value)
        engine=self.engine(seed=2**31-1)
        messages=[[{'role':'user','content':'x'}]]*2
        results=engine.generate(messages,max_new_tokens=512)
        self.assertEqual([r['server_response']['seed'] for r in results],[2**31-1,0])
        count=len(self.requests)
        with self.assertRaises(ValueError):engine.generate(messages,max_new_tokens=513)
        self.assertEqual(len(self.requests),count)
    def test_external_host_and_credentials_reject_without_network(self):
        for endpoint in ('https://example.com','http://localhost:12345','http://user:secret@127.0.0.1:12345','http://127.0.0.1:12345/path'):
            with self.assertRaises(ValueError):LocalVLLMModel('unused','unused',endpoint=endpoint)


if __name__=='__main__':unittest.main()
