"""CPU contract checks; they do not claim any real LoRA GPU inference."""
import unittest
from serve_probe import AdapterEngine

class AdapterDispatchTests(unittest.TestCase):
    def test_every_request_explicitly_carries_the_selected_adapter(self):
        class Engine:
            marker=37
            def __init__(self):self.calls=[]
            def add_request(self,*args,**kwargs):
                self.calls.append((args,kwargs));return 'queued'
        engine=Engine();adapter=object();proxy=AdapterEngine(engine,adapter)
        for index in range(3):self.assertEqual(proxy.add_request(str(index),'prompt','params'),'queued')
        self.assertEqual(proxy.marker,37)
        self.assertTrue(all(call[1]=={'lora_request':adapter} for call in engine.calls))
    def test_engine_rejection_is_not_silently_retried_on_base(self):
        class Engine:
            def add_request(self,*args,**kwargs):raise ValueError('adapter rejected')
        with self.assertRaisesRegex(ValueError,'adapter rejected'):
            AdapterEngine(Engine(),object()).add_request('1','p','s')

if __name__=='__main__':unittest.main()
