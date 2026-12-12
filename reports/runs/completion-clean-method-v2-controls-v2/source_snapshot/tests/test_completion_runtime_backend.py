"""Explicit engine doubles test transport adaptation, not model intelligence."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from agentposttrain.completion_runtime_backend import CompletionRuntimeBackend
from agentposttrain.inference import BackendError


class Engine:
    def __init__(self,text,finish='stop'):self.text,self.finish,self.seen=text,finish,[]
    def generate(self,messages,**kwargs):
        self.seen.append(deepcopy(messages))
        return [{'text':self.text,'finish_reason':self.finish,'input_tokens':17,'output_tokens':9}]
    def metadata(self):return {'scope':'explicit fake engine test only'}


class RuntimeAdapterTests(unittest.TestCase):
    def test_exact_raw_action_and_public_messages_preserved_without_native_schema_injection(self):
        engine=Engine('{"kind":"plan","steps":[]}');adapter=CompletionRuntimeBackend(engine)
        messages=[{'role':'system','content':'trusted schema already inside runtime prompt'}, {'role':'user','content':'public'}]
        tools=[{'type':'function','function':{'name':'get_order'}}];before=deepcopy((messages,tools))
        self.assertEqual(adapter.complete(messages,tools,'plan'),{'kind':'plan','steps':[]})
        self.assertEqual(engine.seen,[[messages]])
        self.assertEqual((messages,tools),before)
        self.assertEqual(adapter.calls[0]['raw_response'],engine.text)
        self.assertEqual(adapter.calls[0]['usage'],{'prompt_tokens':17,'completion_tokens':9})

    def test_invalid_or_truncated_json_is_not_repaired(self):
        for text,finish,code in [('```json\n{}\n```','stop','INVALID_JSON'),('{"kind":"plan","steps":[]}','length','OUTPUT_TRUNCATED')]:
            with self.subTest(code=code):
                adapter=CompletionRuntimeBackend(Engine(text,finish))
                with self.assertRaises(BackendError) as caught:adapter.complete([{'role':'user','content':'x'}],[],'execute')
                self.assertEqual(caught.exception.code,code)
                self.assertEqual(adapter.calls[0]['raw_response'],text)
                self.assertFalse(adapter.calls[0]['success'])

    def test_phase_not_invented_and_no_backend_call_on_bad_phase(self):
        engine=Engine('{}');adapter=CompletionRuntimeBackend(engine)
        with self.assertRaises(ValueError):adapter.complete([],[],'unknown')
        self.assertFalse(engine.seen);self.assertFalse(adapter.calls)


if __name__=='__main__':unittest.main()
